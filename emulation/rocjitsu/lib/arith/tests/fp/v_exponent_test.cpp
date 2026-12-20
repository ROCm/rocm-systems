// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for exponent extraction and power-of-two scaling entry points.

#include "common/registers.h"
#include "fp/captured_gfx11_test.h"
#include "fp/frexp_exp_test.h"
#include "fp/ldexp_test.h"
#include "fp/loose_unary_f64.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include <array>

#include "common/cpu.h"
#include "common/semantics.h"
#include <algorithm>
#include <random>

#include <cmath>
#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI16F16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<16, 32, true>(
      rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI16F16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<16, 32>(rj_internal_arith_v_frexp_exp_i16_f16_w32);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI16F16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<16, 64, true>(
      rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI16F16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<16, 64>(rj_internal_arith_v_frexp_exp_i16_f16_w64);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<32, 32, true>(
      rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<32, 32>(rj_internal_arith_v_frexp_exp_i32_f32_w32);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<32, 64, true>(
      rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<32, 64>(rj_internal_arith_v_frexp_exp_i32_f32_w64);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<64, 32, true>(
      rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<64, 32>(rj_internal_arith_v_frexp_exp_i32_f64_w32);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<64, 64, true>(
      rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx12);
}

// Check integer exponent results, operand selection, and inactive-lane preservation.
TEST(FpFrexpExpI32F64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_frexp_exp<64, 64>(rj_internal_arith_v_frexp_exp_i32_f64_w64);
}

// Check the floating-point mantissa and operand contract.
TEST(FpFrexpMantF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_loose_unary_f64<32>(
      rj_internal_arith_v_frexp_mant_f64_w32_gfx12,
      [](double x) {
        int exponent;
        double value = x;
        if (std::isfinite(x) && x != 0) {
          value = std::frexp(x, &exponent);
        }
        return value;
      },
      true, true, true, false, /*frexp=*/true);
}

// Check the floating-point mantissa and operand contract.
TEST(FpFrexpMantF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_loose_unary_f64<32>(
      rj_internal_arith_v_frexp_mant_f64_w32,
      [](double x) {
        int exponent;
        double value = x;
        if (std::isfinite(x) && x != 0) {
          value = std::frexp(x, &exponent);
        }
        return value;
      },
      false, true, true, false, /*frexp=*/true);
}

// Check the floating-point mantissa and operand contract.
TEST(FpFrexpMantF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_loose_unary_f64<64>(
      rj_internal_arith_v_frexp_mant_f64_w64_gfx12,
      [](double x) {
        int exponent;
        double value = x;
        if (std::isfinite(x) && x != 0) {
          value = std::frexp(x, &exponent);
        }
        return value;
      },
      true, true, true, false, /*frexp=*/true);
}

// Check the floating-point mantissa and operand contract.
TEST(FpFrexpMantF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_loose_unary_f64<64>(
      rj_internal_arith_v_frexp_mant_f64_w64,
      [](double x) {
        int exponent;
        double value = x;
        if (std::isfinite(x) && x != 0) {
          value = std::frexp(x, &exponent);
        }
        return value;
      },
      false, true, true, false, /*frexp=*/true);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<16, 32>(rj_internal_arith_v_ldexp_f16_w32_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<16, 32>(rj_internal_arith_v_ldexp_f16_w32);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<16, 64>(rj_internal_arith_v_ldexp_f16_w64_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<16, 64>(rj_internal_arith_v_ldexp_f16_w64);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<32, 32>(rj_internal_arith_v_ldexp_f32_w32_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<32, 32>(rj_internal_arith_v_ldexp_f32_w32);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<32, 64>(rj_internal_arith_v_ldexp_f32_w64_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<32, 64>(rj_internal_arith_v_ldexp_f32_w64);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<64, 32>(rj_internal_arith_v_ldexp_f64_w32_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<64, 32>(rj_internal_arith_v_ldexp_f64_w32);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<64, 64>(rj_internal_arith_v_ldexp_f64_w64_gfx12);
}

// Check power-of-two scaling, guest controls, and source/destination aliases.
TEST(FpLdexpF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_ldexp<64, 64>(rj_internal_arith_v_ldexp_f64_w64);
}

// Selected gfx1201/model boundaries distinguish tininess before rounding from
// classification of the rounded result. OMOD cannot rescue a tiny or overflowing intermediate.
TEST(FpLdexp, RoundingAndOutputStages) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 =
      int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
              RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>, uint32_t *);
  using namespace rocjitsu::arith::test;
  struct Case {
    int width;
    uint64_t input;
    int exponent;
    uint32_t instruction_flags;
    uint64_t fp;
    uint64_t output;
  };
  const Case cases[] = {
      {16, 0x0400, -1, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0, 0},
      {16, 0x7bff, 1, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0, 0x7c00},
      {16, 0x6bff, -26, 0, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0},
      {32, 0x00ffffff, -1, 0, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0},
      {32, 0x00ffffff, -1, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0, 0},
      {32, 0x00ffffff, -1, 0,
       RJ_INTERNAL_ARITH_FP_ROUND_UP | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0},
      {64, 0x001fffffffffffffULL, -1, 0, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0},
      {64, 0x001fffffffffffffULL, -1, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (const auto &test : cases) {
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << test.width << '/'
                                          << test.instruction_flags << '/' << test.fp);
        Registers<5, 32> r;
        write_fp(r.v, 0, test.width, test.input);
        r.v[2][0] = uint32_t(test.exponent);
        auto call =
            test.width == 16   ? register_case<CaseCall32, rj_internal_arith_v_ldexp_f16_w32_gfx12>
            : test.width == 32 ? register_case<CaseCall32, rj_internal_arith_v_ldexp_f32_w32_gfx12>
                               : register_case<CaseCall32, rj_internal_arith_v_ldexp_f64_w32_gfx12>;
        ASSERT_EQ(call(cpu | semantics | test.fp, 1, test.instruction_flags, r.v + 3, r.v, r.v + 2,
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 3, 0, test.width), test.output);
      }
    }
  }
}

// gfx1201 FREXP components describe the same input after guest flushing.
TEST(FpFrexpF64, PairedSubnormal) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t flush : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS}) {
      Registers<5, 32> r;
      write_fp(r.v, 0, 64, 1);
      uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | flush;
      ASSERT_EQ(rj_internal_arith_v_frexp_mant_f64_w32_gfx12(flags, 1, 0, r.v + 2, r.v, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      ASSERT_EQ(rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12(flags, 1, 0, r.v[4], r.v, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 2, 0, 64), flush ? 0ULL : 0x3fe0000000000000ULL);
      EXPECT_EQ(r.v[4][0], flush ? 0U : uint32_t(-1073));
    }
  }
}

// RDNA3 output scaling is enabled only with flushed outputs and IEEE mode clear.
TEST(FpLdexpF32, Rdna3OmodGate) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (uint64_t fp :
           {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        Registers<3, 32> r;
        r.v[0][0] = 0x3f800000U;
        r.v[1][0] = 0;
        ASSERT_EQ(rj_internal_arith_v_ldexp_f32_w32(cpu | semantics | fp, 1,
                                                    RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[2], r.v[0],
                                                    r.v[1], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[2][0],
                  fp == RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS ? 0x40000000U : 0x3f800000U);
      }
    }
  }
}

// FREXP_MANT quiets signaling NaNs without losing their sign/payload, except on gfx11 with
// IEEE mode clear, which returns them unquieted.

namespace {
using rocjitsu::arith::test::CapturedGfx11;

// gfx1100 LDEXP lanes from the MODE.IEEE-clear corpus (hw1100-noieee): a signaling NaN source
// is returned unquieted, also under directed rounding and OMOD.
const CapturedGfx11 ldexp_f16_lanes[] = {
    {"E32Mode00", 0, 0x100, 0xcb4d7c01, 0x80fd0000, 0, 0xa5a57c01},
    {"E32RoundDown", 0, 0x15a, 0xcb4d7c01, 0x80fd0000, 0, 0xa5a57c01},
    {"NegA", RJ_INTERNAL_ARITH_ALU_NEG_A, 0x1f0, 0x24f27c01, 0x151c0000, 0, 0xa5a5fc01},
    {"Div2", RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x100, 0x5aa27c01, 0xa6020000, 0, 0xa5a57c01},
    {"HighHalves",
     RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D,
     0x1f0, 0xfcd07c01, 0xe94fffff, 0, 0xfcd0a5a5},
};
const CapturedGfx11 ldexp_f32_lanes[] = {
    {"Mode00", 0, 0x100, 0x7f800001, 0x0, 0, 0x7f800001},
    {"RoundDown", 0, 0x15a, 0x7f800001, 0x1, 0, 0x7f800001},
    {"NegA", RJ_INTERNAL_ARITH_ALU_NEG_A, 0x1f0, 0x7f800001, 0x0, 0, 0xff800001},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0x7f800001, 0x0, 0, 0x7f800001},
};
// FREXP_MANT returns a signaling NaN source unquieted in the same corpus.
const CapturedGfx11 frexp_mant_f64_lanes[] = {
    {"E32Mode00", 0, 0x100, 0x7ff0000000000001, 0, 0, 0x7ff0000000000001},
    {"E32RoundDown", 0, 0x15a, 0x7ff0000000000001, 0, 0, 0x7ff0000000000001},
    {"NegA", RJ_INTERNAL_ARITH_ALU_NEG_A, 0x1f0, 0x7ff0000000000001, 0, 0, 0xfff0000000000001},
    {"Mul4", RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x100, 0x7ff0000000000001, 0, 0, 0x7ff0000000000001},
    {"NegativePayload", 0, 0x1f0, 0xfff027eaf1f97f65, 0, 0, 0xfff027eaf1f97f65},
};
const CapturedGfx11 ldexp_f64_lanes[] = {
    {"Mode00", 0, 0x100, 0x7ff0000000000001, 0x0, 0, 0x7ff0000000000001},
    {"RoundDown", 0, 0x15a, 0x7ff0000000000001, 0x1, 0, 0x7ff0000000000001},
    {"NegA", RJ_INTERNAL_ARITH_ALU_NEG_A, 0x1f0, 0x7ff0000000000001, 0x0, 0, 0xfff0000000000001},
    {"Mul2", RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x100, 0x7ff0000000000001, 0x0, 0, 0x7ff0000000000001},
};

TEST(FrexpExponent, SimdBoundaries) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using namespace rocjitsu::arith::test;
  for (int width : {32, 64}) {
    const uint64_t normal = width == 64 ? 0x0010000000000000ULL : 0x00800000ULL;
    const uint64_t infinity = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000ULL;
    const uint64_t sign = 1ULL << (width - 1);
    const int top = width == 64 ? 51 : 22;
    for (uint64_t cpu : supported_cpu_levels()) {
      for (bool flush : {false, true}) {
        for (int scenario = 0; scenario < 3; ++scenario) {
          Registers<4, 32> input;
          for (int lane = 0; lane < 32; ++lane) {
            const int power = (lane / 3) * top / 10;
            uint64_t bits = (1ULL << power) + uint64_t(lane % 3) - 1;
            if (scenario == 1) {
              bits = (lane & 1 ? normal : infinity) + uint64_t(lane % 3) - 1;
            }
            if (scenario == 2) {
              bits = lane & 1 ? 0 : infinity + 1;
            }
            if (lane & 2) {
              bits |= sign;
            }
            write_fp(input.v, lane, width, bits);
          }
          auto call = width == 64
                          ? register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f64_w32>
                          : register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f32_w32>;
          for (int aliasing_offset : {0, 1, 3}) {
            SCOPED_TRACE(::testing::Message() << width << ':' << cpu << ':' << flush << ':'
                                              << scenario << ':' << aliasing_offset);
            auto actual = input;
            uint32_t status = 0x100;
            constexpr uint32_t exec_mask = 0x8000aaaa;
            const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                                   (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
            ASSERT_EQ(call(flags, exec_mask, 0, actual.v + aliasing_offset, actual.v, &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(status, 0x100U);
            actual.expect_preserved(input, aliasing_offset, 1);
            for (int lane = 0; lane < 32; ++lane) {
              uint32_t expected = input.v[aliasing_offset][lane];
              if (exec_mask >> lane & 1) {
                const uint64_t bits = read_fp(input.v, lane, width);
                const double x = fp_value(bits, width);
                int exponent = 0;
                if (std::isfinite(x) && x != 0 && (!flush || (bits & ~sign) >= normal)) {
                  std::frexp(x, &exponent);
                }
                expected = uint32_t(exponent);
              }
              EXPECT_EQ(actual.v[aliasing_offset][lane], expected) << lane;
            }
          }
        }
      }
    }
  }
}
} // namespace

TEST(FpLdexpGfx11, CapturedSignalingNans) {
  using rocjitsu::arith::test::check_captured_gfx11;
  check_captured_gfx11<32, 16>(rj_internal_arith_v_ldexp_f16_w32, ldexp_f16_lanes);
  check_captured_gfx11<64, 16>(rj_internal_arith_v_ldexp_f16_w64, ldexp_f16_lanes);
  check_captured_gfx11<32, 32>(rj_internal_arith_v_ldexp_f32_w32, ldexp_f32_lanes);
  check_captured_gfx11<64, 32>(rj_internal_arith_v_ldexp_f32_w64, ldexp_f32_lanes);
  check_captured_gfx11<32, 64>(rj_internal_arith_v_ldexp_f64_w32, ldexp_f64_lanes);
  check_captured_gfx11<64, 64>(rj_internal_arith_v_ldexp_f64_w64, ldexp_f64_lanes);
}

TEST(FpFrexpMantF64Gfx11, CapturedSignalingNans) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_frexp_mant_f64_w32, frexp_mant_f64_lanes);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_frexp_mant_f64_w64, frexp_mant_f64_lanes);
}

namespace {
// gfx1100 (W7900, mkm2) hw1100-noieee lanes (2026-09-25): denormal inputs decompose when kept
// (0x1f0) and flush to signed zero when input denormals are flushed (0x100).
const CapturedGfx11 frexp_mant_f64_denormal_lanes[] = {
    {"SmallestDenormalKept", 0, 0x1f0, 0x0000000000000001, 0, 0, 0x3fe0000000000000},
    {"LargestNegativeDenormalKept", 0, 0x1f0, 0x800fffffffffffff, 0, 0, 0xbfeffffffffffffe},
    {"SmallestDenormalFlushed", 0, 0x100, 0x0000000000000001, 0, 0, 0},
    {"LargestNegativeDenormalFlushed", 0, 0x100, 0x800fffffffffffff, 0, 0, 0x8000000000000000},
};

// FREXP_EXP_I32_F64 integer exponents from the same corpus and from the gfx1201 (RX 9070 XT)
// rj-valu-audit-local capture (2026-09-28); both cards agree. Denormals kept: 2^-1074 has
// exponent -1073 and the largest denormal -1022; flushed denormals, infinities and NaNs give 0.
struct FrexpExpF64Case {
  uint64_t guest_flags;
  uint64_t input;
  uint32_t expected;
};
const FrexpExpF64Case frexp_exp_f64_cases[] = {
    {0, 0x0000000000000001, 0xfffffbcfU},
    {0, 0x800fffffffffffff, 0xfffffc02U},
    {0, 0x7ff0000000000000, 0},
    {RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, 0x0000000000000001, 0},
};
} // namespace

TEST(FpFrexpMantF64Gfx11, CapturedDenormals) {
  using rocjitsu::arith::test::check_captured_gfx11_exact;
  check_captured_gfx11_exact<32, 64>(rj_internal_arith_v_frexp_mant_f64_w32,
                                     frexp_mant_f64_denormal_lanes);
  check_captured_gfx11_exact<64, 64>(rj_internal_arith_v_frexp_mant_f64_w64,
                                     frexp_mant_f64_denormal_lanes);
}

TEST(FpFrexpExpF64, CapturedExponentsBothArchitectures) {
  using namespace rocjitsu::arith::test;
  for (auto entry : {rj_internal_arith_v_frexp_exp_i32_f64_w32,
                     rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics : hardware_semantics()) {
        for (const FrexpExpF64Case &test : frexp_exp_f64_cases) {
          SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << test.input);
          Registers<4, 32> r;
          write_fp(r.v, 0, 64, test.input);
          r.v[2][0] = 0xa5a5a5a5U;
          ASSERT_EQ(entry(cpu | semantics | test.guest_flags, 1, 0, r.v[2], r.v, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[2][0], test.expected);
        }
      }
    }
  }
}

// SIMD must retain the inherited scalar model across guest modes and exceptional inputs.
TEST(FpLdexpF16, SimdMatchesInheritedRounding) {
  const auto levels = rocjitsu::arith::test::supported_cpu_levels();
  std::minstd_rand random;
  const uint16_t special[] = {0, 0x8000, 1, 0x83ff, 0x7bff, 0x7c00, 0xfc00, 0x7d23};
  for (auto call : {rj_internal_arith_v_ldexp_f16_w32, rj_internal_arith_v_ldexp_f16_w32_gfx12}) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      for (unsigned control = 0; control < 16; ++control) {
        const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               (uint64_t(rounding) << 24) |
                               (control & 1 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                               (control & 2 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                               (control & 4 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0) |
                               (control & 8 && call == rj_internal_arith_v_ldexp_f16_w32
                                    ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
                                    : 0);
        for (unsigned variant = 0; variant < 8; ++variant) {
          const uint32_t modifiers =
              (variant % 4) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
              (variant & 4 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
                                 RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_NEG_A |
                                 RJ_INTERNAL_ARITH_ALU_CLAMP
                           : 0);
          for (int batch = 0; batch < 16; ++batch) {
            uint32_t a[32], b[32], reference[32], actual[32];
            for (int lane = 0; lane < 32; ++lane) {
              uint16_t half = lane < 8 ? special[lane] : uint16_t(random() >> 15);
              uint16_t exponent = batch == 0   ? 0x8000
                                  : batch == 1 ? 0x7fff
                                               : uint16_t(int(random() >> 25) - 32);
              a[lane] = uint32_t(half) * 0x10001U;
              b[lane] = uint32_t(exponent) * 0x10001U;
              reference[lane] = actual[lane] = a[lane];
            }
            const uint32_t *x = a, *y = b;
            uint32_t *d = reference, status = 0x80;
            const uint32_t exec_mask = batch & 1 ? 0xa5555555U : 0xffffffffU;
            ASSERT_EQ(call(flags, exec_mask, modifiers, d, x, y, &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (uint64_t cpu : levels) {
              std::copy(a, a + 32, actual);
              d = actual;
              x = actual; // Selected input aliases D, with the other half preserved.
              ASSERT_EQ(call(flags | cpu, exec_mask, modifiers, d, x, y, &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              for (int lane = 0; lane < 32; ++lane) {
                ASSERT_EQ(actual[lane], reference[lane])
                    << cpu << '/' << rounding << '/' << control << '/' << variant << '/' << batch
                    << '/' << lane;
              }
              EXPECT_EQ(status, 0x80U);
            }
          }
        }
      }
    }
  }
}

TEST(FpLdexpF16Cdna, Qualification) {
  for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
    uint32_t input[64] = {0x7c01}, exponent[64] = {}, result[64] = {};
    const uint32_t *a = input, *b = exponent;
    uint32_t *d = result, status = 0x80;
    const int expected = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                             ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                         : semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                             ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                             : RJ_INTERNAL_ARITH_SUCCESS;
    for (bool wave64 : {false, true}) {
      result[0] = 0xdeadbeef;
      const int error =
          wave64 ? rj_internal_arith_v_ldexp_f16_w64_gfx942(semantics, 1, 0, d, a, b, &status)
                 : rj_internal_arith_v_ldexp_f16_w32_gfx942(semantics, 1, 0, d, a, b, &status);
      EXPECT_EQ(error, expected);
      EXPECT_EQ(result[0], expected ? 0xdeadbeefU : 0xdead7e01U);
      EXPECT_EQ(status, 0x80U);
    }
  }
}

// CDNA accepts Loose and Best Effort for this unqualified encoding.
TEST(FpLdexpCdna, Qualification) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (bool fp64 : {false, true}) {
        SCOPED_TRACE(::testing::Message() << cpu << "/" << semantics << "/" << fp64);
        rocjitsu::arith::test::Registers<6, 64> r{};
        r.v[0][0] = fp64 ? 0x12345678U : 0x7f800123U;
        r.v[1][0] = 0x7ff00000U;
        r.v[4][0] = r.v[5][0] = 0xdeadbeefU;
        uint32_t status = 0x80;
        const int expected =
            semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
            : semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                : RJ_INTERNAL_ARITH_SUCCESS;
        const uint64_t flags = cpu | semantics;
        const int result = fp64 ? rj_internal_arith_v_ldexp_f64_w64_gfx942(flags, 1, 0, r.v + 4,
                                                                           r.v, r.v[2], &status)
                                : rj_internal_arith_v_ldexp_f32_w64_gfx942(flags, 1, 0, r.v[4],
                                                                           r.v[0], r.v[2], &status);
        EXPECT_EQ(result, expected);
        EXPECT_EQ(status, 0x80U);
        if (expected != RJ_INTERNAL_ARITH_SUCCESS) {
          EXPECT_EQ(r.v[4][0], 0xdeadbeefU);
          EXPECT_EQ(r.v[5][0], 0xdeadbeefU);
        }
      }
    }
  }
}

namespace {
// Compare SIMD with the established scalar model over normal waves and raw
// encodings, including signaling NaNs, boundary scales, aliases and sparse EXEC.
template <int Lanes, bool Older, typename Call> void check_ldexp_cpu_agreement(Call call) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  const auto cpus = rocjitsu::arith::test::supported_cpu_levels();
  std::minstd_rand random;
  uint32_t a[Lanes], b[Lanes], expected[Lanes], actual[Lanes];
  const uint32_t *bp = b;
  for (int batch = 0; batch < 8; ++batch) {
    for (int lane = 0; lane < Lanes; ++lane) {
      const uint32_t first = uint32_t(random());
      const uint32_t second = uint32_t(random());
      // Keep high bits for normal inputs; raw waves cover the entire encoding.
      a[lane] = batch < 4
                    ? ((first & 0x40000000U) << 1) | ((first >> 7) & 0x007fffffU) | 0x3f000000U
                    : (first << 1) | (second >> 30);
      b[lane] = uint32_t(int(random() >> 20) % (batch < 4 ? 9 : 601) - (batch < 4 ? 4 : 300));
    }
    a[7] = 0x7f812345U;
    a[8] = 0xff800000U;
    a[9] = 0x80000000U;
    a[10] = 0x00ffffffU;
    b[10] = uint32_t(-1);
    a[11] = 0x7f7fffffU;
    b[11] = 1;
    a[12] = 1;
    b[12] = 24;
    a[13] = 0x80000001U;
    b[13] = 0x80000000U;
    for (uint64_t denorm : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      for (uint64_t rounding : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                                RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
        for (uint64_t mode :
             {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_CLAMP),
              uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
              uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_NEG_A)}) {
          const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | denorm |
                                 rounding | (batch & 1 ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                                 (Older && (batch & 2) ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
          for (Mask exec_mask : {Mask(-1), Mask(0x8000000180000001ULL)}) {
            std::copy_n(a, Lanes, expected);
            const uint32_t *source = expected;
            uint32_t *dest = expected;
            uint32_t status = 0x12345678U;
            ASSERT_EQ(call(flags, exec_mask, mode, dest, source, bp, &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (uint64_t cpu : cpus) {
              SCOPED_TRACE(::testing::Message() << Lanes << '/' << batch << '/' << cpu << '/'
                                                << flags << '/' << mode << '/' << exec_mask);
              std::copy_n(a, Lanes, actual);
              source = actual;
              dest = actual;
              ASSERT_EQ(call(flags | cpu, exec_mask, mode, dest, source, bp, &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x12345678U);
              for (int lane = 0; lane < Lanes; ++lane) {
                EXPECT_EQ(actual[lane], expected[lane]) << lane;
              }
            }
          }
        }
      }
    }
  }
}
} // namespace

// Keep the three existing NaN/output-policy variants on the same SIMD arithmetic.
TEST(FpLdexpF32, ScalarAndSimdAgree) {
  check_ldexp_cpu_agreement<32, true>(rj_internal_arith_v_ldexp_f32_w32);
  check_ldexp_cpu_agreement<64, true>(rj_internal_arith_v_ldexp_f32_w64);
  check_ldexp_cpu_agreement<32, false>(rj_internal_arith_v_ldexp_f32_w32_gfx12);
  check_ldexp_cpu_agreement<64, false>(rj_internal_arith_v_ldexp_f32_w64_gfx12);
  check_ldexp_cpu_agreement<32, true>(rj_internal_arith_v_ldexp_f32_w32_gfx942);
  check_ldexp_cpu_agreement<64, true>(rj_internal_arith_v_ldexp_f32_w64_gfx942);
}

// The existing scalar integer model remains the reference when normal lanes
// use SIMD and neighboring exceptional lanes require individual repair.
// Normal chunks precede a single exceptional lane. Aliasing exposes any repeated stores on restart.
TEST(FpLdexp, SimdRangeAndRestart) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 =
      int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
              RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>, uint32_t *);
  using namespace rocjitsu::arith::test;
  for (bool half : {false, true}) {
    auto call = half ? register_case<CaseCall32, rj_internal_arith_v_ldexp_f16_w32_gfx12>
                     : register_case<CaseCall32, rj_internal_arith_v_ldexp_f64_w32_gfx12>;
    for (unsigned exceptional : {5u, 8u, 16u, 24u}) {
      for (unsigned scenario = 0; scenario < 5; ++scenario) {
        Registers<5, 32> input{};
        for (int i = 0; i < 32; ++i) {
          input.v[0][i] = half ? 0x3c00 : 0;
          input.v[1][i] = 0x3ff00000;
          input.v[2][i] = 1;
        }
        if (scenario ==
            0) { // 1.5 overflows. Its nonzero fraction exposes a NaN on a bad fast path.
          input.v[0][exceptional] = half ? 0x3e00 : 0;
          input.v[1][exceptional] = 0x3ff80000;
          input.v[2][exceptional] = half ? 16 : 1024;
        } else if (scenario == 1 || scenario == 2) {
          input.v[0][exceptional] = 1;
          input.v[1][exceptional] = scenario == 1 ? 0 : 0x7ff00000;
          if (half && scenario == 2) {
            input.v[0][exceptional] = 0x7c01;
          }
          input.v[2][exceptional] = half || scenario == 2 ? 1 : 52;
        } else { // Both ends of the normal output range, with every lane eligible for SIMD.
          input.v[2][exceptional] = scenario == 3 ? (half ? -14 : -1022) : (half ? 15 : 1023);
        }
        for (uint64_t flags : {uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT),
                               uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)}) {
          for (int alias : {0, 1, 2}) {
            if (half && alias == 1) {
              continue;
            }
            uint32_t exec =
                scenario < 3 && exceptional != 5 ? 0x55555555u | (1u << exceptional) : ~0u;
            auto reference = input;
            const uint32_t mode = flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                      ? RJ_INTERNAL_ARITH_ALU_CLAMP
                                      : 0;
            ASSERT_EQ(
                call(flags, exec, mode, reference.v + alias, reference.v, reference.v + 2, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
            for (auto cpu : supported_cpu_levels()) {
              auto actual = input;
              ASSERT_EQ(
                  call(flags | cpu, exec, mode, actual.v + alias, actual.v, actual.v + 2, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
              for (int word = 0; word < (half ? 1 : 2); ++word) {
                for (int i = 0; i < 32; ++i) {
                  EXPECT_EQ(actual.v[alias + word][i], reference.v[alias + word][i])
                      << exceptional << '/' << scenario;
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST(FpLdexpF64, SimdMatchesInheritedScalar) {
  using namespace rocjitsu::arith::test;
  auto input = make_ldexp_inputs<64, 64>();
  const int exponents[] = {INT32_MIN, -1075, -1, 0, 1, 1024, INT32_MAX};
  for (int lane = 0; lane < 64; ++lane) {
    input.v[2][lane] = uint32_t(exponents[lane % 7]);
  }
  const uint64_t special[] = {
      0x7ff0000000000001ULL, 0x7ff8000000000123ULL, 0x7ff0000000000000ULL, 1ULL,
      0x0010000000000000ULL, 0x7fefffffffffffffULL, 0x8000000000000000ULL};
  for (int lane = 0; lane < 7; ++lane) {
    input.v[0][lane] = uint32_t(special[lane]);
    input.v[1][lane] = uint32_t(special[lane] >> 32);
  }
  using Call = decltype(&rj_internal_arith_v_ldexp_f64_w64_gfx942);
  const Call functions[] = {rj_internal_arith_v_ldexp_f64_w64,
                            rj_internal_arith_v_ldexp_f64_w64_gfx12};
  const uint64_t fp_cases[] = {
      0, RJ_INTERNAL_ARITH_FP_ROUND_UP,
      RJ_INTERNAL_ARITH_FP_ROUND_DOWN | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
      RJ_INTERNAL_ARITH_FP_ROUND_ZERO | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_IEEE_MODE};
  for (Call call : functions) {
    {
      for (uint64_t fp : fp_cases) {
        for (uint64_t mode : {0U, RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A,
                              RJ_INTERNAL_ARITH_ALU_CLAMP, RJ_INTERNAL_ARITH_ALU_OMOD_2,
                              RJ_INTERNAL_ARITH_ALU_OMOD_HALF}) {
          for (int aliasing_offset : {0, 1, 6}) {
            constexpr uint64_t exec_mask = 0xa5a5a5a55a5a5a7fULL;
            auto expected = input;
            uint32_t status = 0x10000;
            ASSERT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | fp, exec_mask, mode,
                           expected.v + aliasing_offset, expected.v, expected.v[2], &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (uint64_t cpu : supported_cpu_levels()) {
              SCOPED_TRACE(::testing::Message()
                           << cpu << '/' << RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT << '/'
                           << fp << '/' << mode << '/' << aliasing_offset);
              auto actual = input;
              ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | fp, exec_mask,
                             mode, actual.v + aliasing_offset, actual.v, actual.v[2], &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x10000U);
              actual.expect_preserved(input, aliasing_offset, 2);
              for (int word = 0; word < 2; ++word) {
                for (int lane = 0; lane < 64; ++lane) {
                  EXPECT_EQ(actual.v[aliasing_offset + word][lane],
                            expected.v[aliasing_offset + word][lane]);
                }
              }
            }
          }
        }
      }
    }
  }
}

// Raw gfx1010/gfx1036/gfx1100 and gfx1201 FREXP rows: both infinities
// signal INVALID. Quiet NaN remains silent and a preserved subnormal signals DEN.
TEST(FrexpRdnaStatus, CapturedFp32Specials) {
  uint32_t x[64]{}, d[64]{};
  const uint32_t *a = x;
  uint32_t *out = d;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (auto fn : {rj_internal_arith_v_frexp_mant_f32_w64_gfx10,
                    rj_internal_arith_v_frexp_mant_f32_w64_gfx12,
                    rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx10,
                    rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx12}) {
      bool legacy = fn == rj_internal_arith_v_frexp_mant_f32_w64_gfx10 ||
                    fn == rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx10;
      for (auto sample : std::array<std::array<uint32_t, 2>, 5>{
               {{0x7f800000, 1}, {0xff800000, 1}, {0x7f800001, 1}, {0x7fc00001, 0}, {1, 2}}}) {
        x[63] = sample[0];
        uint32_t causes = 0x100;
        ASSERT_EQ(fn(cpu | semantics | (legacy ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
                     uint64_t(1) << 63, 0, out, a, &causes),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(causes, 0x100u | sample[1]);
      }
    }
  }
}

// With IEEE clear, only Loose takes the inherited gfx908 quieting model; bit-exact modes keep
// the RDNA signaling-NaN result. Mode 3 additionally raises INVALID with DX10_CLAMP clear.
TEST(FrexpRdnaStatus, Gfx10MantissaQuietsSignalingNaNOnlyInLoose) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using CaseCall64 = int (*)(uint64_t, uint64_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using Op32 = CaseCall32;
  using Op64 = CaseCall64;
  struct Case {
    Op32 w32;
    Op64 w64;
    int words;
    uint32_t input[2], loose[2], exact[2];
  };
  const Case cases[] = {
      {register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f16_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f16_w64_gfx10>,
       1,
       {0x5a5a7c01},
       {0x5a5a7e01},
       {0x5a5a7c01}},
      {register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f32_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f32_w64_gfx10>,
       1,
       {0x7f800001},
       {0x7fc00001},
       {0x7f800001}},
      {register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f64_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f64_w64_gfx10>,
       2,
       {0x00000001, 0x7ff00000},
       {0x00000001, 0x7ff80000},
       {0x00000001, 0x7ff00000}},
  };
  constexpr uint64_t modes[] = {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const Case &c : cases) {
      for (uint64_t semantics : modes) {
        for (bool wave64 : {false, true}) {
          uint32_t x[2][64]{}, out[2][64]{};
          const int lane = wave64 ? 63 : 31;
          for (int w = 0; w < c.words; ++w) {
            x[w][lane] = c.input[w];
            out[w][lane] = c.input[w] & 0xffff0000;
          }
          const uint32_t *a[] = {x[0], x[1]};
          uint32_t *d[] = {out[0], out[1]};
          uint32_t status = 0x100;
          const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
          ASSERT_EQ(wave64 ? c.w64(flags, uint64_t(1) << 63, 0, d, a, &status)
                           : c.w32(flags, uint32_t(1) << 31, 0, d, a, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          const uint32_t *expected =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? c.loose : c.exact;
          for (int w = 0; w < c.words; ++w) {
            EXPECT_EQ(out[w][lane], expected[w]) << semantics << ' ' << wave64 << ' ' << w;
          }
          const bool report =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          EXPECT_EQ(status, report ? 0x101u : 0x100u) << semantics << ' ' << wave64;
        }
      }
    }
  }
}

// Encoded CLAMP and OMOD can gate an exception even on integer-result instructions.
// The high source half carries a denormal, the low half and inactive lane carry sNaNs.
TEST(FrexpRdnaStatus, HalfSelectionAndIntegerOutputControls) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (bool legacy : {false, true}) {
      for (bool dx : {false, true}) {
        for (uint32_t control : {0U, RJ_INTERNAL_ARITH_ALU_CLAMP, RJ_INTERNAL_ARITH_ALU_OMOD_2}) {
          uint32_t x[64]{}, result[64]{};
          x[63] = 0x00017c01;
          x[31] = 0x7c010000;
          result[63] = 0x5a5aa5a5;
          uint32_t *d = result;
          const uint32_t *a = x;
          uint32_t status = 0x80;
          const uint64_t flags =
              cpu | policy | (legacy && !dx ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
          const uint32_t mode =
              control | RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D;
          const auto op = legacy ? rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx10
                                 : rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx12;
          ASSERT_EQ(op(flags, UINT64_C(1) << 63, mode, d, a, &status), RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(result[63], 0xffe9a5a5u);
          EXPECT_EQ(result[31], 0u);
          const bool report =
              control != RJ_INTERNAL_ARITH_ALU_CLAMP && !(legacy && (dx || control));
          EXPECT_EQ(status, 0x80u | (report ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0u));
        }
      }
    }
  }
}

TEST(FrexpRdnaStatus, Cdna5KeepsNumericOnlyExponentEntries) {
  rocjitsu::arith::test::check_frexp_exp<16, 32>(rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx1250);
  rocjitsu::arith::test::check_frexp_exp<64, 64>(rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx1250);
}

TEST(FrexpRdnaStatus, ExplicitStatusRequiresStorageEvenForSilentControls) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using CaseCall64 = int (*)(uint64_t, uint64_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  uint32_t inputs[2][64]{}, result[2][64] = {{0x5a5aa5a5}, {0xa5a55a5a}};
  const uint32_t *a[] = {inputs[0], inputs[1]};
  uint32_t *d[] = {result[0], result[1]};
  {
    using Op = CaseCall32;
    const Op entries[] = {
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i16_f16_w32_gfx12>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f32_w32_gfx12>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_exp_i32_f64_w32_gfx12>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f16_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f16_w32>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f16_w32_gfx12>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f32_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f32_w32_gfx11>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f32_w32_gfx12>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f64_w32_gfx10>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f64_w32>,
        register_case<CaseCall32, rj_internal_arith_v_frexp_mant_f64_w32_gfx12>};
    for (Op entry : entries) {
      for (uint64_t control : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP),
                               uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        EXPECT_EQ(entry(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1, control, d,
                        a, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
        EXPECT_EQ(result[0][0], 0x5a5aa5a5u);
        EXPECT_EQ(result[1][0], 0xa5a55a5au);
        EXPECT_EQ(entry(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, control, d, a, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        result[0][0] = 0x5a5aa5a5;
        result[1][0] = 0xa5a55a5a;
      }
    }
  }
  {
    using Op = CaseCall64;
    const Op entries[] = {
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i16_f16_w64_gfx12>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i32_f32_w64_gfx12>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_exp_i32_f64_w64_gfx12>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f16_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f16_w64>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f16_w64_gfx12>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f32_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f32_w64_gfx11>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f32_w64_gfx12>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f64_w64_gfx10>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f64_w64>,
        register_case<CaseCall64, rj_internal_arith_v_frexp_mant_f64_w64_gfx12>};
    for (Op entry : entries) {
      for (uint64_t control : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP),
                               uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        EXPECT_EQ(entry(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1, control, d,
                        a, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
        EXPECT_EQ(result[0][0], 0x5a5aa5a5u);
        EXPECT_EQ(result[1][0], 0xa5a55a5au);
        EXPECT_EQ(entry(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, control, d, a, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        result[0][0] = 0x5a5aa5a5;
        result[1][0] = 0xa5a55a5a;
      }
    }
  }
}

TEST(FrexpRdnaStatus, Gfx10DppSelectedSignalingNaNAndInactiveSource) {
  constexpr uint64_t shr = RJ_INTERNAL_ARITH_DPP16 |
                           (uint64_t{0x111} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                           RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (auto ieee : {uint64_t{0}, uint64_t{RJ_INTERNAL_ARITH_FP_IEEE_MODE}}) {
      for (auto control :
           {uint64_t{0}, RJ_INTERNAL_ARITH_DPP_FI, RJ_INTERNAL_ARITH_DPP_BOUND_CTRL}) {
        uint32_t words[64]{};
        words[38] = 0x3e007d23;
        words[39] = 0x3e001234;
        const uint32_t *a = words;
        uint32_t *d = words, causes = 0x40;
        ASSERT_EQ(rj_internal_arith_v_frexp_mant_f16_w64_gfx10(
                      cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                      uint64_t{1} << 39, shr | control, d, a, &causes),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint32_t expected = control == RJ_INTERNAL_ARITH_DPP_FI
                                      ? (ieee ? 0x3e007f23 : 0x3e007d23)
                                  : control == RJ_INTERNAL_ARITH_DPP_BOUND_CTRL ? 0x3e000000
                                                                                : 0x3e001234;
        EXPECT_EQ(words[39], expected);
        EXPECT_EQ(words[38], 0x3e007d23u);
        EXPECT_EQ(causes, control == RJ_INTERNAL_ARITH_DPP_FI ? 0x41u : 0x40u);
      }
    }
  }
}

TEST(FpLdexpF32, Gfx12ReportsOriginalOperandsOnAliasedWave64) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    {
      const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t a[64]{}, exponent[64]{};
      a[0] = 0x7f800001; // Inactive signaling NaN.
      a[32] = 1;         // Gradual and inexact after halving.
      a[63] = 0x7f7fffff;
      exponent[32] = 0xffffffff;
      exponent[63] = 1;
      const uint32_t *ap = a, *bp = exponent;
      uint32_t *d = a, status = 0x80;
      ASSERT_EQ(rj_internal_arith_v_ldexp_f32_w64_gfx12(cpu | policy, (1ULL << 32) | (1ULL << 63),
                                                        0, d, ap, bp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[0], 0x7f800001u);
      EXPECT_EQ(a[32], 0u);
      EXPECT_EQ(a[63], 0x7f800000u);
      EXPECT_EQ(status, 0x80u | RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM |
                            RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
                            RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
                            RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
    }
  }
}

// Captured on gfx1201. EXEC has only lane 63, FI reads inactive lane 62,
// and all three half selectors choose the high word. A aliases the destination.
TEST(FpLdexpDpp, UpperRowReadsOriginalSourceAndReportsOverflow) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t a[64]{}, b[64]{};
      a[62] = 0x04000000;
      a[63] = 0xdeadbeef;
      b[63] = 0x007fffff;
      uint32_t *dest = a, status = 0x40;
      const uint32_t *source = a, *exponent = b;
      const uint64_t mode = RJ_INTERNAL_ARITH_DPP16 |
                            (UINT64_C(0x111) << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                            (UINT64_C(8) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT) |
                            RJ_INTERNAL_ARITH_DPP_BANK_MASK | RJ_INTERNAL_ARITH_ALU_HIGH_A |
                            RJ_INTERNAL_ARITH_ALU_HIGH_B | RJ_INTERNAL_ARITH_ALU_HIGH_D;
      auto call = [&](uint64_t descriptor) {
        return rj_internal_arith_v_ldexp_f16_w64_gfx12(cpu | policy, UINT64_C(1) << 63, descriptor,
                                                       dest, source, exponent, &status);
      };
      ASSERT_EQ(call(mode | (UINT64_C(1) << 63)), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      ASSERT_EQ(call(mode), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[63], 0xdeadbeefu);
      EXPECT_EQ(status, 0x40u);
      ASSERT_EQ(call(mode | RJ_INTERNAL_ARITH_DPP_FI), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[62], 0x04000000u);
      EXPECT_EQ(a[63], 0x7c00beefu);
      EXPECT_EQ(status, 0x68u);
    }
  }
}

// The decoded SDWA adapter supplies the extracted exponent and source prior to LDEXP.
TEST(FpLdexpSdwa, NormalizedGfx10HalfOperandsRetainRawOmodStatusGate) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t a[64]{}, b[64]{};
      a[63] = 0x7bff;
      b[63] = 2;
      uint32_t *dest = a, status = 0x40;
      const uint32_t *source = a, *exponent = b;
      uint64_t flags = cpu | policy | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
      ASSERT_EQ(rj_internal_arith_v_ldexp_f16_w64_gfx10(flags, UINT64_C(1) << 63,
                                                        RJ_INTERNAL_ARITH_ALU_SDWA, dest, source,
                                                        exponent, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[63], 0x7c00u);
      EXPECT_EQ(status, 0x68u);
      a[63] = 0x7bff;
      status = 0x40;
      ASSERT_EQ(rj_internal_arith_v_ldexp_f16_w64_gfx10(flags, UINT64_C(1) << 63,
                                                        RJ_INTERNAL_ARITH_ALU_SDWA |
                                                            RJ_INTERNAL_ARITH_ALU_OMOD_HALF,
                                                        dest, source, exponent, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[63], 0x7c00u);
      EXPECT_EQ(status, 0x40u);
    }
  }
}

// With IEEE clear, only Loose takes the _gfx942 LDEXP model, which quiets the signaling NaN.
// Every bit-exact mode returns the RDNA3 result, including the routed FP16 DPP8 identity form;
// only mode 3 adds INVALID with DX10_CLAMP clear.
TEST(FpLdexpGfx10, QuietsSignalingNaNOnlyInLoose) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 =
      int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
              RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>, uint32_t *);
  using CaseCall64 =
      int (*)(uint64_t, uint64_t, uint64_t, RegisterOperand<uint32_t>,
              RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>, uint32_t *);
  using Op32 = CaseCall32;
  using Op64 = CaseCall64;
  struct Case {
    Op32 w32;
    Op64 w64;
    uint64_t modifiers;
    int words;
    uint32_t input[2], loose[2], exact[2];
  };
  constexpr uint64_t dpp8_identity =
      RJ_INTERNAL_ARITH_DPP8 | (0xfac688ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT);
  const Case cases[] = {
      {register_case<CaseCall32, rj_internal_arith_v_ldexp_f16_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_ldexp_f16_w64_gfx10>,
       0,
       1,
       {0x5a5a7c01},
       {0x5a5a7e01},
       {0x5a5a7c01}},
      {register_case<CaseCall32, rj_internal_arith_v_ldexp_f16_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_ldexp_f16_w64_gfx10>,
       dpp8_identity,
       1,
       {0x5a5a7c01},
       {0x5a5a7e01},
       {0x5a5a7c01}},
      {register_case<CaseCall32, rj_internal_arith_v_ldexp_f32_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_ldexp_f32_w64_gfx10>,
       0,
       1,
       {0x7f800001},
       {0x7fc00001},
       {0x7f800001}},
      {register_case<CaseCall32, rj_internal_arith_v_ldexp_f64_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_ldexp_f64_w64_gfx10>,
       0,
       2,
       {0x00000001, 0x7ff00000},
       {0x00000001, 0x7ff80000},
       {0x00000001, 0x7ff00000}},
  };
  constexpr uint64_t modes[] = {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const Case &c : cases) {
      for (uint64_t semantics : modes) {
        for (bool wave64 : {false, true}) {
          uint32_t x[2][64]{}, e[64]{}, out[2][64]{};
          const int lane = wave64 ? 63 : 31;
          for (int w = 0; w < c.words; ++w) {
            x[w][lane] = c.input[w];
            out[w][lane] = c.input[w] & 0xffff0000;
          }
          e[lane] = 1;
          const uint32_t *a[] = {x[0], x[1]}, *b[] = {e};
          uint32_t *d[] = {out[0], out[1]};
          uint32_t status = 0x100;
          const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
          const int error = wave64 ? c.w64(flags, uint64_t(1) << 63, c.modifiers, d, a, b, &status)
                                   : c.w32(flags, uint32_t(1) << 31, c.modifiers, d, a, b, &status);
          ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS) << semantics << ' ' << wave64;
          const uint32_t *expected =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? c.loose : c.exact;
          for (int w = 0; w < c.words; ++w) {
            EXPECT_EQ(out[w][lane], expected[w]) << semantics << ' ' << wave64 << ' ' << w;
          }
          const bool report =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          EXPECT_EQ(status, report ? 0x101u : 0x100u) << semantics << ' ' << wave64;
        }
      }
    }
  }
}
