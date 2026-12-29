// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for conversions between FP32 and 32-bit integers.

#include "conversion/conversion32_reference.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Explicit reporting requires storage even with DX10 suppression or no DPP result lanes.
TEST(RdnaConversionStatus, RequiredStoragePrecedesOperandAccess) {
  auto check = [](auto convert) {
    constexpr uint64_t report = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    constexpr uint64_t suppressed =
        RJ_INTERNAL_ARITH_DPP16 | (uint64_t{0xe4} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT);
    for (uint64_t modifiers : {uint64_t{0}, suppressed}) {
      EXPECT_EQ(convert(report, 1, modifiers, nullptr, nullptr, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    }
    EXPECT_EQ(convert(report, 0, 0, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
  };
  check(rj_internal_arith_v_cvt_i32_f32_w32_gfx10);
  check(rj_internal_arith_v_cvt_u16_f16_w64_gfx12);
  check(rj_internal_arith_v_cvt_f16_f32_w64);
  check(rj_internal_arith_v_cvt_f32_f64_w32_gfx10);
  check(rj_internal_arith_v_cvt_f16_i16_w32);
  check(rj_internal_arith_v_cvt_f32_u32_w64_gfx10);
}

enum class Conversion32 {
  SignedToFloat,
  UnsignedToFloat,
  FloatToSigned,
  FloatToUnsigned,
  Nearest,
  Floor
};

// Check FP32/integer conversion results, modifiers, and aliasing for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, bool Gfx12, bool Exact = true, typename Call>
void check_float32(Call call, Conversion32 operation, bool preserves_status = false,
                   bool reports = false, bool status_noop_exact = false) {
  int op = int(operation);
  auto input = conversion_inputs<Lanes>(32);
  if (op < 2) {
    const uint32_t edges[] = {0, 1, 3, 16777217, 16777219, 0xffffffffU, 0x80000000U, 0x7fffffffU};
    for (int lane = 0; lane < 8; ++lane) {
      input.v[0][lane] = edges[lane];
    }
  }
  if (op == 2 || op == 3) {
    // Adjacent FP32 encodings around signed/unsigned saturation and upper-half conversion.
    const uint32_t edges[] = {0x4effffffU, 0x4f000001U, 0x4f7fffffU, 0x4f800000U,
                              0x4f800001U, 0xceffffffU, 0xcf000001U, 0xff800001U};
    for (int lane = 0; lane < 8; ++lane) {
      input.v[0][16 + lane] = edges[lane];
    }
  }
  if (op < 2) {
    const uint32_t *a[] = {input.v[0]};
    uint32_t *d[] = {input.v[6]};
    const auto exec_mask = WaveMask<Lanes>(1) << (Lanes - 1);
    input.v[0][Lanes - 1] = 0x01000001;
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t rounding : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_ROUND_UP}) {
        ASSERT_EQ(invoke_conversion(
                      call, cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | rounding,
                      exec_mask, 0, d, nullptr, a),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(input.v[6][Lanes - 1], rounding ? 0x4b800001U : 0x4b800000U);
      }
    }
  }
  uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_CLAMP |
                       (op < 4 ? RJ_INTERNAL_ARITH_ALU_OMOD_HALF : 0) |
                       (op < 2 ? 0 : RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A);
  check_conversion<Lanes, 1, 1, 1, true>(
      call, input,
      [=](uint64_t a, uint32_t, uint32_t, uint32_t, uint64_t flags, uint32_t mode) {
        if (op < 2) {
          mode = conversion_effective_mode(flags, mode, Gfx12);
        }
        if (op >= 2 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) &&
            (a & 0x7fffffffU) < 0x800000U) {
          a &= 0x80000000U;
        }
        return conversion32_reference(op, uint32_t(a), mode);
      },
      [=](uint64_t actual, uint64_t expected, uint64_t flags, uint32_t mode) {
        if (op < 2) {
          conversion_float(actual, expected, 32);
        } else {
          conversion_bits(actual, expected, flags, mode);
        }
      },
      modifiers, Exact,
      (reports ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
          RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      /*separately_tested_modifiers=*/0, /*status_free=*/preserves_status,
      /*status_noop_exact=*/status_noop_exact,
      /*reports_status=*/reports || (Gfx12 && Exact && op < 2));
}
} // namespace

TEST(ConversionCvtF32U32, RdnaIntegerRoundingAndStickyStatus) {
  for (auto call :
       {rj_internal_arith_v_cvt_f32_u32_w32, rj_internal_arith_v_cvt_f32_u32_w32_gfx10}) {
    uint32_t lanes[32]{};
    const uint32_t *a = lanes;
    uint32_t *d = lanes;
    for (auto cpu : supported_cpu_levels()) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        uint32_t status = 0x55;
        lanes[31] = 0x01000001;
        ASSERT_EQ(call(cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                           RJ_INTERNAL_ARITH_FP_ROUND_UP,
                       1u << 31, 0, d, a, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(lanes[31], 0x4b800001u);
        EXPECT_EQ(status,
                  semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ? 0x55u : 0x75u);
      }
    }
  }
}

TEST(ConversionCvtU32F32, ClassifiesOriginalAliasedHighWave64Lane) {
  for (auto call : {rj_internal_arith_v_cvt_u32_f32_w64_gfx10, rj_internal_arith_v_cvt_u32_f32_w64,
                    rj_internal_arith_v_cvt_u32_f32_w64_gfx12}) {
    struct Sample {
      uint32_t input;
      uint64_t control;
      uint32_t result;
      uint32_t causes;
    };
    const Sample samples[] = {
        {0x3f000000, 0, 0, 0},
        {0x3f000000, RJ_INTERNAL_ARITH_ALU_CLAMP, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
        {0xbf000000, RJ_INTERNAL_ARITH_ALU_CLAMP, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
        {1, RJ_INTERNAL_ARITH_ALU_CLAMP, 0,
         RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
        {0x7f800001, 0, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    };
    for (auto cpu : supported_cpu_levels()) {
      {
        const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
        for (const auto &sample : samples) {
          uint32_t lanes[64] = {0x7f800001};
          const uint32_t *source = lanes;
          uint32_t *dest = lanes;
          lanes[63] = sample.input;
          uint32_t status = 0x80000000;
          ASSERT_EQ(call(cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, uint64_t{1} << 63,
                         sample.control, dest, source, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(lanes[63], sample.result);
          EXPECT_EQ(lanes[0], 0x7f800001u);
          EXPECT_EQ(status, 0x80000000u | sample.causes);
        }
      }
    }
  }
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32I32W32Gfx11, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_f32_i32_w32, Conversion32::SignedToFloat, false,
                           true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32I32W32Gfx12, Arithmetic) {
  check_float32<32, true>(rj_internal_arith_v_cvt_f32_i32_w32_gfx12, Conversion32::SignedToFloat);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32U32W32Gfx11, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_f32_u32_w32, Conversion32::UnsignedToFloat,
                           false, true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32U32W32Gfx12, Arithmetic) {
  check_float32<32, true>(rj_internal_arith_v_cvt_f32_u32_w32_gfx12, Conversion32::UnsignedToFloat);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtI32F32W32Gfx11, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_i32_f32_w32, Conversion32::FloatToSigned,
                           /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtI32F32W32Gfx12, Arithmetic) {
  check_float32<32, true>(rj_internal_arith_v_cvt_i32_f32_w32_gfx12, Conversion32::FloatToSigned,
                          /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtU32F32W32Gfx11, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_u32_f32_w32, Conversion32::FloatToUnsigned,
                           /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtU32F32W32Gfx12, Arithmetic) {
  check_float32<32, true>(rj_internal_arith_v_cvt_u32_f32_w32_gfx12, Conversion32::FloatToUnsigned,
                          /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtNearestI32F32W32, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w32, Conversion32::Nearest,
                           /*preserves_status=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtFloorI32F32W32, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_floor_i32_f32_w32, Conversion32::Floor,
                           /*preserves_status=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32I32W64Gfx11, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_f32_i32_w64, Conversion32::SignedToFloat, false,
                           true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32I32W64Gfx12, Arithmetic) {
  check_float32<64, true>(rj_internal_arith_v_cvt_f32_i32_w64_gfx12, Conversion32::SignedToFloat);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32U32W64Gfx11, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_f32_u32_w64, Conversion32::UnsignedToFloat,
                           false, true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32U32W64Gfx12, Arithmetic) {
  check_float32<64, true>(rj_internal_arith_v_cvt_f32_u32_w64_gfx12, Conversion32::UnsignedToFloat);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtI32F32W64Gfx11, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_i32_f32_w64, Conversion32::FloatToSigned,
                           /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtI32F32W64Gfx12, Arithmetic) {
  check_float32<64, true>(rj_internal_arith_v_cvt_i32_f32_w64_gfx12, Conversion32::FloatToSigned,
                          /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtU32F32W64Gfx11, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_u32_f32_w64, Conversion32::FloatToUnsigned,
                           /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtU32F32W64Gfx12, Arithmetic) {
  check_float32<64, true>(rj_internal_arith_v_cvt_u32_f32_w64_gfx12, Conversion32::FloatToUnsigned,
                          /*preserves_status=*/false, /*reports=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtNearestI32F32W64, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w64, Conversion32::Nearest,
                           /*preserves_status=*/true);
}

// Check FP32/integer conversion results, modifiers, and aliasing.
TEST(ConversionCvtFloorI32F32W64, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_floor_i32_f32_w64, Conversion32::Floor,
                           /*preserves_status=*/true);
}

// gfx1201 captures: guest rounding of wide integers, saturation of infinities and finite
// overflow, and the half-up rounding of CVT_NEAREST and the floor of CVT_FLOOR.
TEST(ConversionFloat32Gfx12, ExactMatchesHardware) {
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_i32_w32_gfx12, 0, 0x7fffffff, 0, 0,
                                   0, 0x4f000000);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_i32_w32_gfx12,
                                   RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0x7fffffff, 0, 0, 0,
                                   0x4effffff);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_u32_w32_gfx12, 0, 0xffffffff, 0, 0,
                                   0, 0x4f800000);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_u32_w32_gfx12,
                                   RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0xffffffff, 0, 0, 0,
                                   0x4f7fffff);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_i32_f32_w32_gfx12, 0, 0x7f7fffff, 0, 0,
                                   0, 0x7fffffff);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_i32_f32_w32_gfx12, 0, 0xff800000, 0, 0,
                                   0, 0x80000000);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_nearest_i32_f32_w32, 0, 0x3fc00000, 0, 0,
                                   0, 2);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_nearest_i32_f32_w32, 0, 0x40200000, 0, 0,
                                   0, 3);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_nearest_i32_f32_w32, 0, 0xc0200000, 0, 0,
                                   0, 0xfffffffe);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_floor_i32_f32_w32, 0, 0xbf000000, 0, 0,
                                   0, 0xffffffff);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_floor_i32_f32_w32, 0, 0xc0200000, 0, 0,
                                   0, 0xfffffffd);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32I32W32Gfx1250, Arithmetic) {
  check_float32<32, true, false>(rj_internal_arith_v_cvt_f32_i32_w32_gfx1250,
                                 Conversion32::SignedToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32I32W64Gfx1250, Arithmetic) {
  check_float32<64, true, false>(rj_internal_arith_v_cvt_f32_i32_w64_gfx1250,
                                 Conversion32::SignedToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32U32W32Gfx1250, Arithmetic) {
  check_float32<32, true, false>(rj_internal_arith_v_cvt_f32_u32_w32_gfx1250,
                                 Conversion32::UnsignedToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32U32W64Gfx1250, Arithmetic) {
  check_float32<64, true, false>(rj_internal_arith_v_cvt_f32_u32_w64_gfx1250,
                                 Conversion32::UnsignedToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI32F32W32Gfx1250, Arithmetic) {
  check_float32<32, true, false>(rj_internal_arith_v_cvt_i32_f32_w32_gfx1250,
                                 Conversion32::FloatToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI32F32W64Gfx1250, Arithmetic) {
  check_float32<64, true, false>(rj_internal_arith_v_cvt_i32_f32_w64_gfx1250,
                                 Conversion32::FloatToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU32F32W32Gfx1250, Arithmetic) {
  check_float32<32, true, false>(rj_internal_arith_v_cvt_u32_f32_w32_gfx1250,
                                 Conversion32::FloatToUnsigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU32F32W64Gfx1250, Arithmetic) {
  check_float32<64, true, false>(rj_internal_arith_v_cvt_u32_f32_w64_gfx1250,
                                 Conversion32::FloatToUnsigned);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtFloorI32F32W32Gfx1250, Arithmetic) {
  check_float32<32, false, false>(rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx1250,
                                  Conversion32::Floor);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtFloorI32F32W64Gfx1250, Arithmetic) {
  check_float32<64, false, false>(rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx1250,
                                  Conversion32::Floor);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNearestI32F32W32Gfx1250, Arithmetic) {
  check_float32<32, false, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx1250,
                                  Conversion32::Nearest);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNearestI32F32W64Gfx1250, Arithmetic) {
  check_float32<64, false, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx1250,
                                  Conversion32::Nearest);
}

// CDNA3/4 integer-to-F32 entries validate instruction controls before declining status.
TEST(ConversionCvtF32IntegerCdna, InvalidModifiersPrecedeUnsupportedStatus) {
  auto check = [](auto convert) {
    for (uint64_t exec : {uint64_t(0), UINT64_MAX}) {
      const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      EXPECT_EQ(convert(flags, exec, RJ_INTERNAL_ARITH_ALU_ABS_A, nullptr, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(convert(flags, exec, 0, nullptr, nullptr),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
  };
  check(rj_internal_arith_v_cvt_f32_i32_w32_gfx942);
  check(rj_internal_arith_v_cvt_f32_i32_w64_gfx942);
  check(rj_internal_arith_v_cvt_f32_u32_w32_gfx942);
  check(rj_internal_arith_v_cvt_f32_u32_w64_gfx942);
  check(rj_internal_arith_v_cvt_f32_i32_w32_gfx950);
  check(rj_internal_arith_v_cvt_f32_i32_w64_gfx950);
  check(rj_internal_arith_v_cvt_f32_u32_w32_gfx950);
  check(rj_internal_arith_v_cvt_f32_u32_w64_gfx950);
}

// gfx942 shares the RDNA3 model and matches MI300X captures.
TEST(ConversionCvtF32I32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_i32_w32_gfx942,
                                 Conversion32::SignedToFloat);
}

TEST(ConversionCvtF32I32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_i32_w64_gfx942,
                                 Conversion32::SignedToFloat);
}

TEST(ConversionCvtF32U32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_u32_w32_gfx942,
                                 Conversion32::UnsignedToFloat);
}

TEST(ConversionCvtF32U32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_u32_w64_gfx942,
                                 Conversion32::UnsignedToFloat);
}

TEST(ConversionCvtI32F32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_i32_f32_w32_gfx942,
                                 Conversion32::FloatToSigned);
}

TEST(ConversionCvtI32F32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_i32_f32_w64_gfx942,
                                 Conversion32::FloatToSigned);
}

TEST(ConversionCvtU32F32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_u32_f32_w32_gfx942,
                                 Conversion32::FloatToUnsigned);
}

TEST(ConversionCvtU32F32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_u32_f32_w64_gfx942,
                                 Conversion32::FloatToUnsigned);
}

TEST(ConversionCvtFloorI32F32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx942,
                                 Conversion32::Floor,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtFloorI32F32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx942,
                                 Conversion32::Floor,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtNearestI32F32W32Gfx942, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx942,
                                 Conversion32::Nearest,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtNearestI32F32W64Gfx942, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx942,
                                 Conversion32::Nearest,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

// gfx950 shares the RDNA3/gfx942 model and matches MI350X captures.
TEST(ConversionCvtF32I32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_i32_w32_gfx950,
                                 Conversion32::SignedToFloat);
}

TEST(ConversionCvtF32I32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_i32_w64_gfx950,
                                 Conversion32::SignedToFloat);
}

TEST(ConversionCvtF32U32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_u32_w32_gfx950,
                                 Conversion32::UnsignedToFloat);
}

TEST(ConversionCvtF32U32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_u32_w64_gfx950,
                                 Conversion32::UnsignedToFloat);
}

TEST(ConversionCvtI32F32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_i32_f32_w32_gfx950,
                                 Conversion32::FloatToSigned);
}

TEST(ConversionCvtI32F32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_i32_f32_w64_gfx950,
                                 Conversion32::FloatToSigned);
}

TEST(ConversionCvtU32F32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_u32_f32_w32_gfx950,
                                 Conversion32::FloatToUnsigned);
}

TEST(ConversionCvtU32F32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_u32_f32_w64_gfx950,
                                 Conversion32::FloatToUnsigned);
}

TEST(ConversionCvtFloorI32F32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx950,
                                 Conversion32::Floor,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtFloorI32F32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx950,
                                 Conversion32::Floor,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtNearestI32F32W32Gfx950, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx950,
                                 Conversion32::Nearest,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

TEST(ConversionCvtNearestI32F32W64Gfx950, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx950,
                                 Conversion32::Nearest,
                                 /*preserves_status=*/false, /*reports=*/false,
                                 /*status_noop_exact=*/true);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 numeric model across all 84 MODEs.
TEST(ConversionCvtF32I32W32Gfx10, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_i32_w32_gfx10,
                                 Conversion32::SignedToFloat, false, true);
}

TEST(ConversionCvtF32I32W64Gfx10, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_i32_w64_gfx10,
                                 Conversion32::SignedToFloat, false, true);
}

TEST(ConversionCvtF32U32W32Gfx10, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_f32_u32_w32_gfx10,
                                 Conversion32::UnsignedToFloat, false, true);
}

TEST(ConversionCvtF32U32W64Gfx10, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_f32_u32_w64_gfx10,
                                 Conversion32::UnsignedToFloat, false, true);
}

TEST(ConversionCvtI32F32W32Gfx10, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_i32_f32_w32_gfx10,
                                 Conversion32::FloatToSigned,
                                 /*preserves_status=*/false, /*reports=*/true);
}

TEST(ConversionCvtI32F32W64Gfx10, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_i32_f32_w64_gfx10,
                                 Conversion32::FloatToSigned,
                                 /*preserves_status=*/false, /*reports=*/true);
}

TEST(ConversionCvtU32F32W32Gfx10, Arithmetic) {
  check_float32<32, false, true>(rj_internal_arith_v_cvt_u32_f32_w32_gfx10,
                                 Conversion32::FloatToUnsigned,
                                 /*preserves_status=*/false, /*reports=*/true);
}

TEST(ConversionCvtU32F32W64Gfx10, Arithmetic) {
  check_float32<64, false, true>(rj_internal_arith_v_cvt_u32_f32_w64_gfx10,
                                 Conversion32::FloatToUnsigned,
                                 /*preserves_status=*/false, /*reports=*/true);
}

TEST(ConversionCvtFloorI32F32W32Gfx10, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_floor_i32_f32_w32_gfx10, Conversion32::Floor,
                           /*preserves_status=*/true);
}

TEST(ConversionCvtFloorI32F32W64Gfx10, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_floor_i32_f32_w64_gfx10, Conversion32::Floor,
                           /*preserves_status=*/true);
}

TEST(ConversionCvtNearestI32F32W32Gfx10, Arithmetic) {
  check_float32<32, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w32_gfx10, Conversion32::Nearest,
                           /*preserves_status=*/true);
}

TEST(ConversionCvtNearestI32F32W64Gfx10, Arithmetic) {
  check_float32<64, false>(rj_internal_arith_v_cvt_nearest_i32_f32_w64_gfx10, Conversion32::Nearest,
                           /*preserves_status=*/true);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030).
TEST(ConversionFloat32Gfx10, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_i32_w32_gfx10, 0x1f5, 0, 0x7fffffff, 0, 0, 0, 0x4f000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_i32_w32_gfx10, 0x1fa, 0, 0x7fffffff, 0, 0, 0, 0x4effffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_u32_w32_gfx10, 0x100, RJ_INTERNAL_ARITH_ALU_OMOD_2, 1, 0, 0, 0,
      0x40000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_i32_f32_w32_gfx10, 0x1f0, 0, 0x7f7fffff, 0, 0, 0, 0x7fffffffU);
}

// gfx1100 (W7900, mkm2) lanes: hw1100-noieee (2026-09-25, MODE.IEEE clear) for 0x1f0/0x100 and
// the Track C hw1100-wide corpus (2026-11-18) for round toward +inf (0x1f5) and -inf (0x1fa).
// INT_MAX rounds up to 2^31 toward +inf and down to its predecessor toward -inf; UINT_MAX
// likewise; mul:2 of 1 applies with output denormals flushed; float-to-integer saturates and maps
// NaN to zero, while the floor form maps NaN to the positive limit.
TEST(ConversionFloat32Gfx11, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_i32_w32, 0x1f5, 0, 0x7fffffff, 0, 0, 0, 0x4f000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_i32_w32, 0x1fa, 0, 0x7fffffff, 0, 0, 0, 0x4effffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_u32_w32, 0x1f5, 0, 0xffffffff, 0, 0, 0, 0x4f800000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_u32_w32, 0x1fa, 0, 0xffffffff, 0, 0, 0, 0x4f7fffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_u32_w32, 0x100, RJ_INTERNAL_ARITH_ALU_OMOD_2, 1, 0, 0, 0,
      0x40000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_i32_f32_w32, 0x1f0, 0, 0x7f7fffff, 0, 0, 0, 0x7fffffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_i32_f32_w32, 0x1f0, 0, 0xff800000, 0, 0, 0, 0x80000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_i32_f32_w32, 0x1f0, 0, 0x7fc00000, 0, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_u32_f32_w32, 0x1f0, 0, 0x7f800000, 0, 0, 0, 0xffffffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_floor_i32_f32_w32, 0x1f0, 0, 0x7fc00000, 0, 0, 0, 0x7fffffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_floor_i32_f32_w32, 0x1f0, 0, 0x7f800001, 0, 0, 0, 0x7fffffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_nearest_i32_f32_w32, 0x1f0, 0, 0x3fc00000, 0, 0, 0, 2);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_nearest_i32_f32_w32, 0x1f0, 0, 0xbfc00000, 0, 0, 0, 0xffffffffU);
}

// gfx1201 hardware-verified status for v_cvt_f32_{i,u}32: INX only, suppressed by OMOD/CLAMP.
TEST(ConversionCvtF32IntGfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    bool is_unsigned;
    uint32_t input;
    uint32_t mode;
    uint32_t causes;
  } cases[] = {
      {false, 0x01000000U, 0, 0},
      {false, 0x01000001U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {false, 0x01000001U, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
      {false, 0x01000001U, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      {true, 0x01000000U, 0, 0},
      {true, 0xffffffffU, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {true, 0xffffffffU, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &sample : cases) {
      Registers<2, 32> r;
      r.v[0][0] = sample.input;
      uint32_t status = 0x80U;
      auto fn = sample.is_unsigned ? rj_internal_arith_v_cvt_f32_u32_w32_gfx12
                                   : rj_internal_arith_v_cvt_f32_i32_w32_gfx12;
      ASSERT_EQ(fn(cpu | semantics, 1U, sample.mode, r.v[1], r.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | sample.causes);
    }
  }
}

// An inexact input restricted to the upper half must reach the caller's sticky word.
TEST(ConversionCvtF32I32W64Gfx12, Lane63Status) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    Registers<2, 64> r;
    r.v[0][63] = 0x01000001U;
    uint32_t status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_cvt_f32_i32_w64_gfx12(cpu | semantics, 1ULL << 63, 0, r.v[1],
                                                        r.v[0], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][63], 0x4b800000U);
    EXPECT_EQ(status, 0xa0U);
  }
}
