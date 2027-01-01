// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for conversions involving FP64 and split-word VGPR results.

#include "common/conversion64_reference.h"
#include "common/registers.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

enum class Conversion64 {
  SignedToDouble,
  UnsignedToDouble,
  DoubleToSigned,
  DoubleToUnsigned,
  FloatToDouble,
  DoubleToFloat
};

// Check wide conversions and split-word destination aliases for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, int InputWords, int OutputWords, bool Gfx12, bool Exact = true, typename Call>
void check_float64(Call call, Conversion64 operation, bool preserves_status = false,
                   bool reports = false) {
  int op = int(operation);
  auto input = conversion_inputs<Lanes>(InputWords == 2 ? 64 : 32);
  if (op < 2) {
    input.v[0][0] = 3;
    input.v[0][1] = 0x7fffffffU;
    input.v[0][2] = 0xffffffffU;
  }
  if (operation == Conversion64::DoubleToFloat && Gfx12) {
    const uint32_t *a[] = {input.v[0], input.v[1]};
    uint32_t *d[] = {input.v[6]};
    input.v[0][0] = 0x6789abcd;
    input.v[1][0] = 0xfff12345;
    for (uint64_t cpu : supported_cpu_levels()) {
      ASSERT_EQ(invoke_conversion(call, cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                  WaveMask<Lanes>(1), 0, d, nullptr, a),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(input.v[6][0], 0xffc91a2bU);
    }
    input = conversion_inputs<Lanes>(InputWords == 2 ? 64 : 32);
  }
  uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP |
                       (op < 2 ? 0 : RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A);
  check_conversion<Lanes, 1, InputWords, OutputWords, false>(
      call, input,
      [=](uint64_t a, uint32_t, uint32_t, uint32_t, uint64_t flags, uint32_t mode) {
        if (op != 2 && op != 3) {
          mode = conversion_effective_mode(flags, mode, Gfx12);
        }
        if (op == 4 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) &&
            (a & 0x7fffffffU) < 0x800000U) {
          a &= 0x80000000U;
        }
        if (op == 5 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
            (a & 0x7fffffffffffffffULL) < 0x380ffffff0000000ULL) {
          a &= 0x8000000000000000ULL;
        }
        uint64_t result = conversion64_reference(op, a, mode);
        if (op == 4 && (a & 0x7fffffffU) > 0x7f800000U) {
          uint32_t bits = uint32_t(a);
          if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
            bits &= 0x7fffffffU;
          }
          if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
            bits ^= 0x80000000U;
          }
          result = (uint64_t(bits & 0x80000000U) << 32) | 0x7ff0000000000000ULL |
                   (uint64_t(bits & 0x7fffffU) << 29);
          if (Gfx12 || (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
            result |= 1ULL << 51;
          }
          if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
            result = 0;
          }
        }
        return result;
      },
      [=](uint64_t actual, uint64_t expected, uint64_t flags, uint32_t mode) {
        if (op == 2 || op == 3) {
          conversion_bits(actual, expected, flags, mode);
        } else if (op == 4 && !Gfx12 && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
          EXPECT_EQ(actual, expected);
        } else {
          conversion_float(actual, expected, OutputWords * 32);
        }
      },
      modifiers, Exact,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      /*separately_tested_modifiers=*/0, /*status_free=*/preserves_status,
      /*status_noop_exact=*/false, /*reports_status=*/reports);
}
} // namespace

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64I32W32Gfx11, Arithmetic) {
  check_float64<32, 1, 2, false>(rj_internal_arith_v_cvt_f64_i32_w32, Conversion64::SignedToDouble,
                                 /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64I32W32Gfx12, Arithmetic) {
  check_float64<32, 1, 2, true>(rj_internal_arith_v_cvt_f64_i32_w32_gfx12,
                                Conversion64::SignedToDouble,
                                /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64U32W32Gfx11, Arithmetic) {
  check_float64<32, 1, 2, false>(rj_internal_arith_v_cvt_f64_u32_w32,
                                 Conversion64::UnsignedToDouble,
                                 /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64U32W32Gfx12, Arithmetic) {
  check_float64<32, 1, 2, true>(rj_internal_arith_v_cvt_f64_u32_w32_gfx12,
                                Conversion64::UnsignedToDouble,
                                /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtI32F64W32Gfx11, Arithmetic) {
  check_float64<32, 2, 1, false>(rj_internal_arith_v_cvt_i32_f64_w32, Conversion64::DoubleToSigned,
                                 /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtI32F64W32Gfx12, Arithmetic) {
  check_float64<32, 2, 1, true>(rj_internal_arith_v_cvt_i32_f64_w32_gfx12,
                                Conversion64::DoubleToSigned,
                                /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtU32F64W32Gfx11, Arithmetic) {
  check_float64<32, 2, 1, false>(rj_internal_arith_v_cvt_u32_f64_w32,
                                 Conversion64::DoubleToUnsigned,
                                 /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtU32F64W32Gfx12, Arithmetic) {
  check_float64<32, 2, 1, true>(rj_internal_arith_v_cvt_u32_f64_w32_gfx12,
                                Conversion64::DoubleToUnsigned,
                                /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64F32W32Gfx11, Arithmetic) {
  check_float64<32, 1, 2, false>(rj_internal_arith_v_cvt_f64_f32_w32, Conversion64::FloatToDouble,
                                 /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64F32W32Gfx12, Arithmetic) {
  check_float64<32, 1, 2, true>(rj_internal_arith_v_cvt_f64_f32_w32_gfx12,
                                Conversion64::FloatToDouble,
                                /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF32F64W32Gfx11, Arithmetic) {
  check_float64<32, 2, 1, false>(rj_internal_arith_v_cvt_f32_f64_w32, Conversion64::DoubleToFloat,
                                 /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF32F64W32Gfx12, Arithmetic) {
  check_float64<32, 2, 1, true>(rj_internal_arith_v_cvt_f32_f64_w32_gfx12,
                                Conversion64::DoubleToFloat,
                                /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64I32W64Gfx11, Arithmetic) {
  check_float64<64, 1, 2, false>(rj_internal_arith_v_cvt_f64_i32_w64, Conversion64::SignedToDouble,
                                 /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64I32W64Gfx12, Arithmetic) {
  check_float64<64, 1, 2, true>(rj_internal_arith_v_cvt_f64_i32_w64_gfx12,
                                Conversion64::SignedToDouble,
                                /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64U32W64Gfx11, Arithmetic) {
  check_float64<64, 1, 2, false>(rj_internal_arith_v_cvt_f64_u32_w64,
                                 Conversion64::UnsignedToDouble,
                                 /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64U32W64Gfx12, Arithmetic) {
  check_float64<64, 1, 2, true>(rj_internal_arith_v_cvt_f64_u32_w64_gfx12,
                                Conversion64::UnsignedToDouble,
                                /*preserves_status=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtI32F64W64Gfx11, Arithmetic) {
  check_float64<64, 2, 1, false>(rj_internal_arith_v_cvt_i32_f64_w64, Conversion64::DoubleToSigned,
                                 /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtI32F64W64Gfx12, Arithmetic) {
  check_float64<64, 2, 1, true>(rj_internal_arith_v_cvt_i32_f64_w64_gfx12,
                                Conversion64::DoubleToSigned,
                                /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtU32F64W64Gfx11, Arithmetic) {
  check_float64<64, 2, 1, false>(rj_internal_arith_v_cvt_u32_f64_w64,
                                 Conversion64::DoubleToUnsigned,
                                 /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtU32F64W64Gfx12, Arithmetic) {
  check_float64<64, 2, 1, true>(rj_internal_arith_v_cvt_u32_f64_w64_gfx12,
                                Conversion64::DoubleToUnsigned,
                                /*preserves_status=*/false, true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64F32W64Gfx11, Arithmetic) {
  check_float64<64, 1, 2, false>(rj_internal_arith_v_cvt_f64_f32_w64, Conversion64::FloatToDouble,
                                 /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF64F32W64Gfx12, Arithmetic) {
  check_float64<64, 1, 2, true>(rj_internal_arith_v_cvt_f64_f32_w64_gfx12,
                                Conversion64::FloatToDouble,
                                /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF32F64W64Gfx11, Arithmetic) {
  check_float64<64, 2, 1, false>(rj_internal_arith_v_cvt_f32_f64_w64, Conversion64::DoubleToFloat,
                                 /*preserves_status=*/false, /*reports=*/true);
}

// Check wide conversions and split-word destination aliases.
TEST(ConversionCvtF32F64W64Gfx12, Arithmetic) {
  check_float64<64, 2, 1, true>(rj_internal_arith_v_cvt_f32_f64_w64_gfx12,
                                Conversion64::DoubleToFloat,
                                /*preserves_status=*/false, /*reports=*/true);
}

// Ties, tiny values, and finite overflow distinguish all four guest rounding modes.
// These small binary cases are exact; no host rounding-mode changes are involved.
TEST(ConversionRounding, GuestModes) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  struct Case {
    uint64_t input;
    uint32_t expected[4]; // nearest, upward, downward, toward zero
  };
  const Case half_cases[] = {
      {0x3f801000U, {0x3c00, 0x3c01, 0x3c00, 0x3c00}},
      {0xbf801000U, {0xbc00, 0xbc00, 0xbc01, 0xbc00}},
      {0x33000000U, {0, 1, 0, 0}},
      {0x47800000U, {0x7c00, 0x7c00, 0x7bff, 0x7bff}},
  };
  const Case float_cases[] = {
      {0x3ff0000010000000ULL, {0x3f800000, 0x3f800001, 0x3f800000, 0x3f800000}},
      {0xbff0000010000000ULL, {0xbf800000, 0xbf800000, 0xbf800001, 0xbf800000}},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int direction = 0; direction < 4; ++direction) {
      auto check = [&](const Case &test, bool half) {
        Registers<3, 32> r{};
        for (int lane = 0; lane < 32; ++lane) {
          r.v[0][lane] = uint32_t(test.input);
          r.v[1][lane] = uint32_t(test.input >> 32);
          r.v[2][lane] = 0;
        }
        uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | (uint64_t(direction) << 24);
        auto call = half ? register_case<CaseCall32, rj_internal_arith_v_cvt_f16_f32_w32_gfx12>
                         : register_case<CaseCall32, rj_internal_arith_v_cvt_f32_f64_w32_gfx12>;
        ASSERT_EQ(call(flags, 0xffffffffU, 0, r.v + 2, r.v, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(r.v[2][lane], test.expected[direction]) << cpu << '/' << direction;
        }
      };
      for (const auto &test : half_cases) {
        check(test, true);
      }
      for (const auto &test : float_cases) {
        check(test, false);
      }
    }
  }
}

// gfx1201 captures: guest rounding of FP64 overflow, quieted widening NaN payloads, NaNs and
// negative inputs to zero, saturation, and exact unsigned widening.
TEST(ConversionFloat64Gfx12, ExactMatchesHardware) {
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_f64_w32_gfx12, 0,
                                   0x7fefffffffffffffULL, 0, 0, 0, 0x7f800000);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_f64_w32_gfx12,
                                   RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0x7fefffffffffffffULL, 0, 0, 0,
                                   0x7f7fffff);
  expect_captured_conversion<1, 2>(rj_internal_arith_v_cvt_f64_f32_w32_gfx12, 0, 0x7f800001, 0, 0,
                                   0, 0x7ff8000020000000ULL);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_i32_f64_w32_gfx12, 0,
                                   0x7ff8000000000000ULL, 0, 0, 0, 0);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_u32_f64_w32_gfx12, 0,
                                   0xbff0000000000000ULL, 0, 0, 0, 0);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_u32_f64_w32_gfx12, 0,
                                   0x41f0000000000000ULL, 0, 0, 0, 0xffffffff);
  expect_captured_conversion<1, 2>(rj_internal_arith_v_cvt_f64_u32_w32_gfx12, 0, 0xffffffff, 0, 0,
                                   0, 0x41efffffffe00000ULL);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32F64W32Gfx1250, Arithmetic) {
  check_float64<32, 2, 1, true, false>(rj_internal_arith_v_cvt_f32_f64_w32_gfx1250,
                                       Conversion64::DoubleToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32F64W64Gfx1250, Arithmetic) {
  check_float64<64, 2, 1, true, false>(rj_internal_arith_v_cvt_f32_f64_w64_gfx1250,
                                       Conversion64::DoubleToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64F32W32Gfx1250, Arithmetic) {
  check_float64<32, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_f32_w32_gfx1250,
                                       Conversion64::FloatToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64F32W64Gfx1250, Arithmetic) {
  check_float64<64, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_f32_w64_gfx1250,
                                       Conversion64::FloatToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64I32W32Gfx1250, Arithmetic) {
  check_float64<32, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_i32_w32_gfx1250,
                                       Conversion64::SignedToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64I32W64Gfx1250, Arithmetic) {
  check_float64<64, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_i32_w64_gfx1250,
                                       Conversion64::SignedToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64U32W32Gfx1250, Arithmetic) {
  check_float64<32, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_u32_w32_gfx1250,
                                       Conversion64::UnsignedToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF64U32W64Gfx1250, Arithmetic) {
  check_float64<64, 1, 2, true, false>(rj_internal_arith_v_cvt_f64_u32_w64_gfx1250,
                                       Conversion64::UnsignedToDouble);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI32F64W32Gfx1250, Arithmetic) {
  check_float64<32, 2, 1, true, false>(rj_internal_arith_v_cvt_i32_f64_w32_gfx1250,
                                       Conversion64::DoubleToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI32F64W64Gfx1250, Arithmetic) {
  check_float64<64, 2, 1, true, false>(rj_internal_arith_v_cvt_i32_f64_w64_gfx1250,
                                       Conversion64::DoubleToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU32F64W32Gfx1250, Arithmetic) {
  check_float64<32, 2, 1, true, false>(rj_internal_arith_v_cvt_u32_f64_w32_gfx1250,
                                       Conversion64::DoubleToUnsigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU32F64W64Gfx1250, Arithmetic) {
  check_float64<64, 2, 1, true, false>(rj_internal_arith_v_cvt_u32_f64_w64_gfx1250,
                                       Conversion64::DoubleToUnsigned);
}

// gfx942 shares the RDNA3 model and matches MI300X captures.
TEST(ConversionCvtF32F64W32Gfx942, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w32_gfx942,
                                       Conversion64::DoubleToFloat);
}

TEST(ConversionCvtF32F64W64Gfx942, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w64_gfx942,
                                       Conversion64::DoubleToFloat);
}

TEST(ConversionCvtF64F32W32Gfx942, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w32_gfx942,
                                       Conversion64::FloatToDouble);
}

TEST(ConversionCvtF64F32W64Gfx942, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w64_gfx942,
                                       Conversion64::FloatToDouble);
}

TEST(ConversionCvtF64I32W32Gfx942, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_i32_w32_gfx942,
                                       Conversion64::SignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64I32W64Gfx942, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_i32_w64_gfx942,
                                       Conversion64::SignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W32Gfx942, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_u32_w32_gfx942,
                                       Conversion64::UnsignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W64Gfx942, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_u32_w64_gfx942,
                                       Conversion64::UnsignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtI32F64W32Gfx942, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w32_gfx942,
                                       Conversion64::DoubleToSigned);
}

TEST(ConversionCvtI32F64W64Gfx942, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w64_gfx942,
                                       Conversion64::DoubleToSigned);
}

TEST(ConversionCvtU32F64W32Gfx942, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w32_gfx942,
                                       Conversion64::DoubleToUnsigned);
}

TEST(ConversionCvtU32F64W64Gfx942, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w64_gfx942,
                                       Conversion64::DoubleToUnsigned);
}

// gfx950 shares the RDNA3/gfx942 model and matches MI350X captures.
TEST(ConversionCvtF32F64W32Gfx950, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w32_gfx950,
                                       Conversion64::DoubleToFloat);
}

TEST(ConversionCvtF32F64W64Gfx950, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w64_gfx950,
                                       Conversion64::DoubleToFloat);
}

TEST(ConversionCvtF64F32W32Gfx950, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w32_gfx950,
                                       Conversion64::FloatToDouble);
}

TEST(ConversionCvtF64F32W64Gfx950, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w64_gfx950,
                                       Conversion64::FloatToDouble);
}

TEST(ConversionCvtF64I32W32Gfx950, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_i32_w32_gfx950,
                                       Conversion64::SignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64I32W64Gfx950, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_i32_w64_gfx950,
                                       Conversion64::SignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W32Gfx950, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_u32_w32_gfx950,
                                       Conversion64::UnsignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W64Gfx950, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_u32_w64_gfx950,
                                       Conversion64::UnsignedToDouble, /*preserves_status=*/true);
}

TEST(ConversionCvtI32F64W32Gfx950, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w32_gfx950,
                                       Conversion64::DoubleToSigned);
}

TEST(ConversionCvtI32F64W64Gfx950, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w64_gfx950,
                                       Conversion64::DoubleToSigned);
}

TEST(ConversionCvtU32F64W32Gfx950, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w32_gfx950,
                                       Conversion64::DoubleToUnsigned);
}

TEST(ConversionCvtU32F64W64Gfx950, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w64_gfx950,
                                       Conversion64::DoubleToUnsigned);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 numeric model across all 84 MODEs.
TEST(ConversionCvtF32F64W32Gfx10, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w32_gfx10,
                                       Conversion64::DoubleToFloat, /*preserves_status=*/false,
                                       /*reports=*/true);
}

TEST(ConversionCvtF32F64W64Gfx10, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_f32_f64_w64_gfx10,
                                       Conversion64::DoubleToFloat, /*preserves_status=*/false,
                                       /*reports=*/true);
}

TEST(ConversionCvtF64F32W32Gfx10, Arithmetic) {
  check_float64<32, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w32_gfx10,
                                       Conversion64::FloatToDouble, /*preserves_status=*/false,
                                       /*reports=*/true);
}

TEST(ConversionCvtF64F32W64Gfx10, Arithmetic) {
  check_float64<64, 1, 2, false, true>(rj_internal_arith_v_cvt_f64_f32_w64_gfx10,
                                       Conversion64::FloatToDouble, /*preserves_status=*/false,
                                       /*reports=*/true);
}

TEST(ConversionCvtF64I32W32Gfx10, Arithmetic) {
  check_float64<32, 1, 2, false>(rj_internal_arith_v_cvt_f64_i32_w32_gfx10,
                                 Conversion64::SignedToDouble,
                                 /*preserves_status=*/true);
}

TEST(ConversionCvtF64I32W64Gfx10, Arithmetic) {
  check_float64<64, 1, 2, false>(rj_internal_arith_v_cvt_f64_i32_w64_gfx10,
                                 Conversion64::SignedToDouble,
                                 /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W32Gfx10, Arithmetic) {
  check_float64<32, 1, 2, false>(rj_internal_arith_v_cvt_f64_u32_w32_gfx10,
                                 Conversion64::UnsignedToDouble,
                                 /*preserves_status=*/true);
}

TEST(ConversionCvtF64U32W64Gfx10, Arithmetic) {
  check_float64<64, 1, 2, false>(rj_internal_arith_v_cvt_f64_u32_w64_gfx10,
                                 Conversion64::UnsignedToDouble,
                                 /*preserves_status=*/true);
}

TEST(ConversionCvtI32F64W32Gfx10, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w32_gfx10,
                                       Conversion64::DoubleToSigned, /*preserves_status=*/false,
                                       true);
}

TEST(ConversionCvtI32F64W64Gfx10, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_i32_f64_w64_gfx10,
                                       Conversion64::DoubleToSigned, /*preserves_status=*/false,
                                       true);
}

TEST(ConversionCvtU32F64W32Gfx10, Arithmetic) {
  check_float64<32, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w32_gfx10,
                                       Conversion64::DoubleToUnsigned, /*preserves_status=*/false,
                                       true);
}

TEST(ConversionCvtU32F64W64Gfx10, Arithmetic) {
  check_float64<64, 2, 1, false, true>(rj_internal_arith_v_cvt_u32_f64_w64_gfx10,
                                       Conversion64::DoubleToUnsigned, /*preserves_status=*/false,
                                       true);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030).
TEST(ConversionFloat64Gfx10, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 32>(
      rj_internal_arith_v_cvt_f64_f32_w32_gfx10, 0x1f0, 0, 0x7f800001, 0, 0, 0,
      0x7ff0000020000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 32>(
      rj_internal_arith_v_cvt_f64_f32_w32_gfx10, 0x3f0, 0, 0x7f800001, 0, 0, 0,
      0x7ff8000020000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f64_w32_gfx10, 0x1f5, 0, 0xffefffffffffffffULL, 0, 0, 0,
      0xff7fffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f64_w32_gfx10, 0x1fa, 0, 0x7fefffffffffffffULL, 0, 0, 0,
      0x7f7fffffU);
}

// gfx1100 (W7900, mkm2) lanes: hw1100-noieee (2026-09-25, MODE.IEEE clear) for 0x1f0/0x100,
// hw2-gfx1100 (2026-10-06) for IEEE set (0x3f0) and the Track C hw1100-wide corpus (2026-11-18)
// for round toward +inf (0x1f5) and -inf (0x1fa). Widening a signaling NaN keeps it signaling
// with IEEE clear and quiets it with IEEE set; narrowing the largest double stays finite toward
// the opposite sign; mul:2 applies with output denormals flushed; unsigned results map negative
// and NaN inputs to zero.
TEST(ConversionFloat64Gfx11, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 32>(
      rj_internal_arith_v_cvt_f64_f32_w32, 0x1f0, 0, 0x7f800001, 0, 0, 0, 0x7ff0000020000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 32>(
      rj_internal_arith_v_cvt_f64_f32_w32, 0x3f0, 0, 0x7f800001, 0, 0, 0, 0x7ff8000020000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 32>(
      rj_internal_arith_v_cvt_f64_f32_w32, 0x1f5, 0, 0x00800000, 0, 0, 0, 0x3810000000000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f64_w32, 0x1f5, 0, 0xffefffffffffffffULL, 0, 0, 0, 0xff7fffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f64_w32, 0x1fa, 0, 0x7fefffffffffffffULL, 0, 0, 0, 0x7f7fffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f64_w32, 0x100, RJ_INTERNAL_ARITH_ALU_OMOD_2,
      0x3ff0000000000000ULL, 0, 0, 0, 0x40000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 2, 64>(
      rj_internal_arith_v_cvt_f64_i32_w32, 0x1f0, 0, 0xffffffff, 0, 0, 0, 0xbff0000000000000ULL);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 64>(
      rj_internal_arith_v_cvt_u32_f64_w32, 0x1f0, 0, 0x8000000000000000ULL, 0, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 64>(
      rj_internal_arith_v_cvt_u32_f64_w32, 0x1f0, 0, 0x800fffffffffffffULL, 0, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 64>(
      rj_internal_arith_v_cvt_u32_f64_w32, 0x1f0, 0, 0xbff0000000000000ULL, 0, 0, 0, 0);
}
