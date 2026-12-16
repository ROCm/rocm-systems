// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for conversions between FP16, FP32, and 16-bit integers.

#include "common/cpu.h"
#include "common/floating_point.h"
#include "conversion/conversion16_reference.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <algorithm>
#include <bit>
#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

enum class Conversion16 {
  SignedToHalf,
  UnsignedToHalf,
  HalfToSigned,
  HalfToUnsigned,
  FloatToHalf,
  HalfToFloat
};

// gfx1010/1036/1100: encoded scaling suppresses both causes even when
// IEEE mode disables the numerical scaling. Only the final active lane overflows.
TEST(ConversionCvtF16U16, RdnaEncodedOmodAndDx10Gate) {
  for (auto call :
       {rj_internal_arith_v_cvt_f16_u16_w64_gfx10, rj_internal_arith_v_cvt_f16_u16_w64}) {
    uint32_t input[64]{}, output[64]{};
    const uint32_t *a = input;
    uint32_t *d = output;
    input[63] = 0xffff;
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        for (bool dx10_off : {true, false}) {
          for (bool omod : {true, false}) {
            uint32_t status = 0x40;
            const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                   (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
            ASSERT_EQ(call(flags, uint64_t{1} << 63, omod ? RJ_INTERNAL_ARITH_ALU_OMOD_2 : 0, d, a,
                           &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(output[63], 0x7c00u);
            EXPECT_EQ(status, 0x40u | (semantics != RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT &&
                                               dx10_off && !omod
                                           ? 0x28u
                                           : 0u));
          }
        }
      }
      output[63] = 0x1234;
      EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                     uint64_t{1} << 63, 0, d, a, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(output[63], 0x1234u);
    }
  }
}

TEST(ConversionCvtF16F32, Gfx12DistinguishesConversionAndScaleOverflow) {
  uint32_t input[32]{}, output[32]{};
  const uint32_t *source = input;
  uint32_t *dest = output;
  for (auto cpu : supported_cpu_levels()) {
    {
      const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      const auto flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_ROUND_ZERO;
      struct Sample {
        uint32_t raw, mode, result, causes;
      };
      const Sample samples[] = {
          {0x47800000, 0, 0x7bff,
           RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
          {0x47800000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x77ff,
           RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW},
          {0x47000000, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7bff, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW},
          {1, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM},
      };
      for (const auto &sample : samples) {
        input[31] = sample.raw;
        output[31] = 0xa5a50000;
        uint32_t status = 0x40;
        ASSERT_EQ(rj_internal_arith_v_cvt_f16_f32_w32_gfx12(flags, 1u << 31, sample.mode, dest,
                                                            source, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(output[31], 0xa5a50000u | sample.result);
        EXPECT_EQ(status, 0x40u | sample.causes);
      }
    }
  }
}

// Check FP16 conversion results, modifiers, and aliasing for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, bool Gfx12, bool Cdna = false, bool Exact = true, bool CdnaStatus = false,
          typename Call>
void check_float16(Call call, Conversion16 operation, bool reports = false) {
  int op = int(operation);
  auto input = conversion_inputs<Lanes>(op == 4 ? 32 : 16);
  if (op == 4) {
    // FP32 values at and beside half rounding ties, tininess and overflow.
    const uint32_t edges[] = {0x3f801000U, 0x3f800fffU, 0x3f801001U, 0x3f803000U,
                              0x387fefffU, 0x387ff000U, 0x38800000U, 0x477ff000U};
    for (int lane = 0; lane < 8; ++lane) {
      input.v[0][16 + lane] = edges[lane];
    }
  }
  uint64_t modifiers =
      (CdnaStatus ? 0 : RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP) |
      (op < 2 ? 0 : RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A) |
      (op == 4 ? 0 : RJ_INTERNAL_ARITH_ALU_HIGH_A) | (op == 5 ? 0 : RJ_INTERNAL_ARITH_ALU_HIGH_D);
  check_conversion<Lanes, 1, 1, 1, true>(
      call, input,
      [=](uint64_t a, uint32_t, uint32_t, uint32_t old, uint64_t flags, uint32_t mode) {
        uint32_t raw = uint32_t(a);
        if (op != 2 && op != 3) {
          mode = conversion_effective_mode(flags, mode, Gfx12);
        }
        int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0;
        uint16_t half = uint16_t(raw >> shift);
        if (!Gfx12 && (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
            ((op == 5 && (half & 0x7fff) > 0x7c00) ||
             (op == 4 && (raw & 0x7fffffff) > 0x7f800000))) {
          mode &= ~RJ_INTERNAL_ARITH_ALU_CLAMP;
        }
        if (op == 5 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) &&
            (half & 0x7fff) < 0x400) {
          raw = uint32_t(half & 0x8000) << shift;
        }
        // The inherited conversion model flushes a tiny destination before
        // subnormal rounding; the midpoint here is at full FP16 precision.
        if (op == 4 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
            (raw & 0x7fffffffU) < 0x387ff000U) {
          raw &= 0x80000000U;
        }
        uint32_t result =
            conversion16_reference(op, raw, old, mode, flags & RJ_INTERNAL_ARITH_FP16_OVFL);
        // Inherited gfx1100 widening behavior: IEEE=0 preserves sNaN payload bits
        // through OMOD. CLAMP replaces NaN with zero unless DX10_CLAMP_OFF is set.
        if (op == 5 && !Gfx12 && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) &&
            !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) && (half & 0x7fff) > 0x7c00) {
          result = (uint32_t(half & 0x8000) << 16) | 0x7f800000U | (uint32_t(half & 0x3ff) << 13);
          if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
            result &= 0x7fffffffU;
          }
          if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
            result ^= 0x80000000U;
          }
        }
        if constexpr (Cdna) {
          if (op != 5 && !(mode & RJ_INTERNAL_ARITH_ALU_HIGH_D)) {
            result &= 0xffffU;
          }
        }
        return result;
      },
      [=](uint64_t actual, uint64_t expected, uint64_t flags, uint32_t mode) {
        if (op == 2 || op == 3 ||
            (op == 5 && !Gfx12 && !(flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE))) {
          EXPECT_EQ(actual, expected);
        } else if (op == 5) {
          conversion_float(actual, expected, 32);
        } else {
          int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
          uint32_t keep = ~(0xffffU << shift);
          EXPECT_EQ(uint32_t(actual) & keep, uint32_t(expected) & keep);
          float a = f16_value(uint16_t(actual >> shift)),
                e = f16_value(uint16_t(expected >> shift));
          conversion_float(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(e), 32);
        }
      },
      modifiers, Exact,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
          ((reports || CdnaStatus || (op == 5 && !Gfx12)) ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
                                                          : 0),
      ((Cdna && (op < 2 || op == 4)) || (!Gfx12 && op == 5) ? RJ_INTERNAL_ARITH_CVT_SDWA : 0) |
          (CdnaStatus ? RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP : 0),
      /*status_free=*/true, /*status_noop_exact=*/false,
      /*reports_status=*/reports || CdnaStatus || (Gfx12 && Exact && (op == 0 || op == 1)),
      /*reports_silent=*/false, /*sample_dpp=*/true, /*status_unsupported_modifiers=*/0,
      /*dpp_status=*/!CdnaStatus);
}

// Probe 1A, 2026-12-03, RX 5700 XT gfx1010 and RX 6800 XT gfx1030:
// SDWA and VOP3 agree across ROUND/DENORM/FP16_OVFL controls. Narrowing happens
// before div2; prescaling would incorrectly produce 0x7800/0x7bff.
TEST(ConversionGfx10, SdwaNarrowsBeforeOutputScaling) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (bool saturate : {false, true}) {
        for (bool from_float : {false, true}) {
          uint32_t input[64], output[64];
          for (int lane = 0; lane < 64; ++lane) {
            input[lane] = from_float ? 0x47ffe000U : 0xffffU;
            output[lane] = 0xdeadbeefU;
          }
          const uint32_t *a = input;
          uint32_t *d = output;
          uint32_t state = 0x100;
          const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                 (saturate ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
          for (bool wave64 : {false, true}) {
            const uint64_t active = wave64 ? (1ULL << 63) | 1 : 1;
            const uint64_t mode = RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF;
            const int error = wave64 ? (from_float ? rj_internal_arith_v_cvt_f16_f32_w64_gfx10
                                                   : rj_internal_arith_v_cvt_f16_u16_w64_gfx10)(
                                           flags, active, mode, d, a, &state)
                                     : (from_float ? rj_internal_arith_v_cvt_f16_f32_w32_gfx10
                                                   : rj_internal_arith_v_cvt_f16_u16_w32_gfx10)(
                                           flags, uint32_t(active), mode, d, a, &state);
            ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(output[0], saturate ? 0x77ffU : 0x7c00U);
            EXPECT_EQ(output[63], wave64 ? (saturate ? 0x77ffU : 0x7c00U) : 0xdeadbeefU);
            EXPECT_EQ(output[1], 0xdeadbeefU);
            EXPECT_EQ(state, 0x100U);
          }
        }
      }
    }
  }
}

} // namespace

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16I16W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_f16_i16_w32, Conversion16::SignedToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16I16W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_f16_i16_w32_gfx12, Conversion16::SignedToHalf);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16U16W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_f16_u16_w32, Conversion16::UnsignedToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16U16W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_f16_u16_w32_gfx12, Conversion16::UnsignedToHalf);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtI16F16W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_i16_f16_w32, Conversion16::HalfToSigned, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtI16F16W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_i16_f16_w32_gfx12, Conversion16::HalfToSigned,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtU16F16W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_u16_f16_w32, Conversion16::HalfToUnsigned, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtU16F16W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_u16_f16_w32_gfx12, Conversion16::HalfToUnsigned,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16F32W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_f16_f32_w32, Conversion16::FloatToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16F32W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_f16_f32_w32_gfx12, Conversion16::FloatToHalf,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32F16W32Gfx11, Arithmetic) {
  check_float16<32, false>(rj_internal_arith_v_cvt_f32_f16_w32, Conversion16::HalfToFloat, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32F16W32Gfx12, Arithmetic) {
  check_float16<32, true>(rj_internal_arith_v_cvt_f32_f16_w32_gfx12, Conversion16::HalfToFloat,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16I16W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_f16_i16_w64, Conversion16::SignedToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16I16W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_f16_i16_w64_gfx12, Conversion16::SignedToHalf);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16U16W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_f16_u16_w64, Conversion16::UnsignedToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16U16W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_f16_u16_w64_gfx12, Conversion16::UnsignedToHalf);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtI16F16W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_i16_f16_w64, Conversion16::HalfToSigned, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtI16F16W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_i16_f16_w64_gfx12, Conversion16::HalfToSigned,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtU16F16W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_u16_f16_w64, Conversion16::HalfToUnsigned, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtU16F16W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_u16_f16_w64_gfx12, Conversion16::HalfToUnsigned,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16F32W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_f16_f32_w64, Conversion16::FloatToHalf, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF16F32W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_f16_f32_w64_gfx12, Conversion16::FloatToHalf,
                          true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32F16W64Gfx11, Arithmetic) {
  check_float16<64, false>(rj_internal_arith_v_cvt_f32_f16_w64, Conversion16::HalfToFloat, true);
}

// Check FP16 conversion results, modifiers, and aliasing.
TEST(ConversionCvtF32F16W64Gfx12, Arithmetic) {
  check_float16<64, true>(rj_internal_arith_v_cvt_f32_f16_w64_gfx12, Conversion16::HalfToFloat,
                          true);
}

TEST(ConversionCvtF16I16W32Gfx942, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w32_gfx942,
                                       Conversion16::SignedToHalf);
}

TEST(ConversionCvtF16I16W64Gfx942, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w64_gfx942,
                                       Conversion16::SignedToHalf);
}

TEST(ConversionCvtF16U16W32Gfx942, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w32_gfx942,
                                       Conversion16::UnsignedToHalf);
}

TEST(ConversionCvtF16U16W64Gfx942, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w64_gfx942,
                                       Conversion16::UnsignedToHalf);
}

TEST(ConversionCvtI16F16W32Gfx942, Arithmetic) {
  check_float16<32, false, true, true, true>(rj_internal_arith_v_cvt_i16_f16_w32_gfx942,
                                             Conversion16::HalfToSigned);
}

TEST(ConversionCvtI16F16W64Gfx942, Arithmetic) {
  check_float16<64, false, true, true, true>(rj_internal_arith_v_cvt_i16_f16_w64_gfx942,
                                             Conversion16::HalfToSigned);
}

TEST(ConversionCvtU16F16W32Gfx942, Arithmetic) {
  check_float16<32, false, true, true, true>(rj_internal_arith_v_cvt_u16_f16_w32_gfx942,
                                             Conversion16::HalfToUnsigned);
}

TEST(ConversionCvtU16F16W64Gfx942, Arithmetic) {
  check_float16<64, false, true, true, true>(rj_internal_arith_v_cvt_u16_f16_w64_gfx942,
                                             Conversion16::HalfToUnsigned);
}

TEST(ConversionCvtF16F32W32Gfx942, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w32_gfx942,
                                       Conversion16::FloatToHalf);
}

TEST(ConversionCvtF16F32W64Gfx942, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w64_gfx942,
                                       Conversion16::FloatToHalf);
}

// The inherited SDWA prescale keeps 65535/2 finite; VOP3 rounds 65535 to Inf first.
// SDWA prescaling remains loose-only until SDWA captures are reviewed.
TEST(ConversionCvtF16F32Gfx942, SdwaPrescaling) {
  using namespace rocjitsu::arith::test;
  const uint32_t source_bits[] = {0x477fff00U, 0x7f800000U, 0x7fc00000U, 0x80000000U};
  const uint32_t expected[] = {0x7800U, 0x7c00U, 0x7e00U, 0};
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      uint32_t source[64], result[64];
      for (int lane = 0; lane < 64; ++lane) {
        source[lane] = source_bits[lane % 4];
        result[lane] = 0xdeadbeefU;
      }
      const uint32_t *a = source;
      uint32_t *d = result;
      uint32_t status = 0x10;
      ASSERT_EQ(
          rj_internal_arith_v_cvt_f16_f32_w64_gfx942(
              cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
              ~0ULL, RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF, d, a, &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(result[lane], expected[lane % 4]);
      }
      EXPECT_EQ(status, 0x10U);
    }
    uint32_t source[64]{0x477fff00U}, result[64]{0xdeadbeefU};
    const uint32_t *a = source;
    uint32_t *d = result;
    uint32_t status = 0x10;
    EXPECT_EQ(rj_internal_arith_v_cvt_f16_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                  1ULL, RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF, d, a,
                  &status),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    EXPECT_EQ(result[0], 0xdeadbeefU);
    EXPECT_EQ(status, 0x10U);
  }
}

// Native widening must preserve the scalar model for every half encoding and NaN policy.
TEST(ConversionCvtF32F16W32Gfx11, AllEncodings) {
  uint32_t input[32], expected[32], actual[32];
  const uint32_t *a = input;
  const auto levels = supported_cpu_levels();
  for (uint64_t ieee : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
    for (int base = 0; base < 65536; base += 32) {
      for (int lane = 0; lane < 32; ++lane) {
        input[lane] = uint32_t(base + lane);
      }
      uint32_t *d = expected;
      ASSERT_EQ(rj_internal_arith_v_cvt_f32_f16_w32(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | ieee, ~0U,
                                                    0, d, a, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (uint64_t cpu : levels) {
        d = actual;
        ASSERT_EQ(rj_internal_arith_v_cvt_f32_f16_w32(
                      cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | ieee, ~0U, 0, d, a, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          ASSERT_EQ(actual[lane], expected[lane]) << "half=" << input[lane] << " cpu=" << cpu;
        }
      }
    }
  }
}

// gfx1201 captures: guest rounding and FP16_OVFL saturation on narrowing, NaNs to zero on
// integer conversion, and quieted widening NaN payloads. FP16 results keep the high D half.
TEST(ConversionFloat16Gfx12, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  for (uint64_t guest :
       {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_ZERO, RJ_INTERNAL_ARITH_FP16_OVFL}) {
    const uint64_t expected = guest ? 0xa5a57bffU : 0xa5a57c00U;
    expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f16_f32_w32_gfx12, guest, 0x7f7fffff,
                                     0, 0, d, expected);
    expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f16_u16_w32_gfx12, guest, 0xed09ffff,
                                     0, 0, d, expected);
  }
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_u16_f16_w32_gfx12, 0, 0xc0e0fc00, 0, 0,
                                   d, 0xa5a50000U);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_u16_f16_w32_gfx12, 0, 0x93c17e00, 0, 0,
                                   d, 0xa5a50000U);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_f32_f16_w32_gfx12, 0, 0xd70f7c01, 0, 0,
                                   d, 0x7fc02000);
}

// These CDNA5 entry points reject status before validating modifiers or touching operands.
TEST(ConversionCvtF16IntegerGfx1250, UnsupportedStatusPrecedesInvalidModifiers) {
  auto check = [](auto convert) {
    uint32_t input[64]{}, output[64]{};
    const uint32_t *a = input;
    uint32_t *d = output;
    std::fill_n(output, 64, 0xdeadbeefU);
    for (uint64_t exec : {uint64_t(0), UINT64_MAX}) {
      uint32_t status = 0x8055;
      EXPECT_EQ(convert(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, exec,
                        RJ_INTERNAL_ARITH_ALU_ABS_A, d, a, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(status, 0x8055U);
      for (auto word : output) {
        EXPECT_EQ(word, 0xdeadbeefU);
      }
    }
  };
  check(rj_internal_arith_v_cvt_f16_i16_w32_gfx1250);
  check(rj_internal_arith_v_cvt_f16_i16_w64_gfx1250);
  check(rj_internal_arith_v_cvt_f16_u16_w32_gfx1250);
  check(rj_internal_arith_v_cvt_f16_u16_w64_gfx1250);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16F32W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_f16_f32_w32_gfx1250,
                                        Conversion16::FloatToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16F32W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_f16_f32_w64_gfx1250,
                                        Conversion16::FloatToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16I16W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_f16_i16_w32_gfx1250,
                                        Conversion16::SignedToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16I16W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_f16_i16_w64_gfx1250,
                                        Conversion16::SignedToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16U16W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_f16_u16_w32_gfx1250,
                                        Conversion16::UnsignedToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF16U16W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_f16_u16_w64_gfx1250,
                                        Conversion16::UnsignedToHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32F16W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_f32_f16_w32_gfx1250,
                                        Conversion16::HalfToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtF32F16W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_f32_f16_w64_gfx1250,
                                        Conversion16::HalfToFloat);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI16F16W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_i16_f16_w32_gfx1250,
                                        Conversion16::HalfToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtI16F16W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_i16_f16_w64_gfx1250,
                                        Conversion16::HalfToSigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU16F16W32Gfx1250, Arithmetic) {
  check_float16<32, true, false, false>(rj_internal_arith_v_cvt_u16_f16_w32_gfx1250,
                                        Conversion16::HalfToUnsigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtU16F16W64Gfx1250, Arithmetic) {
  check_float16<64, true, false, false>(rj_internal_arith_v_cvt_u16_f16_w64_gfx1250,
                                        Conversion16::HalfToUnsigned);
}

// gfx942 shares the RDNA3 widening model and matches MI300X captures.
TEST(ConversionCvtF32F16W32Gfx942, Arithmetic) {
  check_float16<32, false, false, true>(rj_internal_arith_v_cvt_f32_f16_w32_gfx942,
                                        Conversion16::HalfToFloat);
}

TEST(ConversionCvtF32F16W64Gfx942, Arithmetic) {
  check_float16<64, false, false, true>(rj_internal_arith_v_cvt_f32_f16_w64_gfx942,
                                        Conversion16::HalfToFloat);
}

// gfx950 shares the gfx942 model and matches MI350X captures.
TEST(ConversionCvtF16I16W32Gfx950, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w32_gfx950,
                                       Conversion16::SignedToHalf);
}

TEST(ConversionCvtF16I16W64Gfx950, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w64_gfx950,
                                       Conversion16::SignedToHalf);
}

TEST(ConversionCvtF16U16W32Gfx950, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w32_gfx950,
                                       Conversion16::UnsignedToHalf);
}

TEST(ConversionCvtF16U16W64Gfx950, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w64_gfx950,
                                       Conversion16::UnsignedToHalf);
}

TEST(ConversionCvtI16F16W32Gfx950, Arithmetic) {
  check_float16<32, false, true, true, true>(rj_internal_arith_v_cvt_i16_f16_w32_gfx950,
                                             Conversion16::HalfToSigned);
}

TEST(ConversionCvtI16F16W64Gfx950, Arithmetic) {
  check_float16<64, false, true, true, true>(rj_internal_arith_v_cvt_i16_f16_w64_gfx950,
                                             Conversion16::HalfToSigned);
}

TEST(ConversionCvtU16F16W32Gfx950, Arithmetic) {
  check_float16<32, false, true, true, true>(rj_internal_arith_v_cvt_u16_f16_w32_gfx950,
                                             Conversion16::HalfToUnsigned);
}

TEST(ConversionCvtU16F16W64Gfx950, Arithmetic) {
  check_float16<64, false, true, true, true>(rj_internal_arith_v_cvt_u16_f16_w64_gfx950,
                                             Conversion16::HalfToUnsigned);
}

TEST(ConversionCvtF16F32W32Gfx950, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w32_gfx950,
                                       Conversion16::FloatToHalf);
}

TEST(ConversionCvtF16F32W64Gfx950, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w64_gfx950,
                                       Conversion16::FloatToHalf);
}

TEST(ConversionCvtF32F16W32Gfx950, Arithmetic) {
  check_float16<32, false, false, true>(rj_internal_arith_v_cvt_f32_f16_w32_gfx950,
                                        Conversion16::HalfToFloat);
}

TEST(ConversionCvtF32F16W64Gfx950, Arithmetic) {
  check_float16<64, false, false, true>(rj_internal_arith_v_cvt_f32_f16_w64_gfx950,
                                        Conversion16::HalfToFloat);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match RDNA3 FP16 conversions across all 84 MODEs
// (including SDWA) and accept strict numeric mode 2 while rejecting mode 3.
TEST(ConversionCvtF16I16W32Gfx10, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w32_gfx10,
                                       Conversion16::SignedToHalf, true);
}
TEST(ConversionCvtF16I16W64Gfx10, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_i16_w64_gfx10,
                                       Conversion16::SignedToHalf, true);
}
TEST(ConversionCvtF16U16W32Gfx10, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w32_gfx10,
                                       Conversion16::UnsignedToHalf, true);
}
TEST(ConversionCvtF16U16W64Gfx10, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_u16_w64_gfx10,
                                       Conversion16::UnsignedToHalf, true);
}
TEST(ConversionCvtI16F16W32Gfx10, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_i16_f16_w32_gfx10,
                                       Conversion16::HalfToSigned, true);
}
TEST(ConversionCvtI16F16W64Gfx10, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_i16_f16_w64_gfx10,
                                       Conversion16::HalfToSigned, true);
}
TEST(ConversionCvtU16F16W32Gfx10, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_u16_f16_w32_gfx10,
                                       Conversion16::HalfToUnsigned, true);
}
TEST(ConversionCvtU16F16W64Gfx10, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_u16_f16_w64_gfx10,
                                       Conversion16::HalfToUnsigned, true);
}
TEST(ConversionCvtF16F32W32Gfx10, Arithmetic) {
  check_float16<32, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w32_gfx10,
                                       Conversion16::FloatToHalf, true);
}
TEST(ConversionCvtF16F32W64Gfx10, Arithmetic) {
  check_float16<64, false, true, true>(rj_internal_arith_v_cvt_f16_f32_w64_gfx10,
                                       Conversion16::FloatToHalf, true);
}
// Scaled GFX10 SDWA narrowing (F32, U16 and I16 sources) rounds to FP16 before OMOD in every
// mode, so strict modes accept it (gfx1010/gfx1030 Probe 1A: v_cvt_f16_u16_sdwa 65535 div:2 gives
// 0x7c00 at MODE=0). Mode 3 reports causes only without encoded OMOD and with DX10_CLAMP clear;
// IEEE mode disables the multiplier but an encoded OMOD still suppresses status.
TEST(ConversionCvtF16F32Gfx10, ScaledSdwaNarrowingRoundsBeforeOmod) {
  using namespace rocjitsu::arith::test;
  using W32 = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *, uint32_t *);
  using W64 = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *, const uint32_t *, uint32_t *);
  struct Case {
    W32 w32;
    W64 w64;
    uint32_t source, unscaled, mul2, div2, causes;
  };
  constexpr uint32_t overflow =
      RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
  const Case cases[] = {
      {rj_internal_arith_v_cvt_f16_f32_w32_gfx10, rj_internal_arith_v_cvt_f16_f32_w64_gfx10,
       0x3f800000U, 0x3c00U, 0x4000U, 0x3800U, 0},
      {rj_internal_arith_v_cvt_f16_u16_w32_gfx10, rj_internal_arith_v_cvt_f16_u16_w64_gfx10,
       0x00000001U, 0x3c00U, 0x4000U, 0x3800U, 0},
      {rj_internal_arith_v_cvt_f16_i16_w32_gfx10, rj_internal_arith_v_cvt_f16_i16_w64_gfx10,
       0x0000ffffU, 0xbc00U, 0xc000U, 0xb800U, 0},
      // Prescaling would produce 0x7bff for div:2; hardware overflows to infinity first.
      {rj_internal_arith_v_cvt_f16_u16_w32_gfx10, rj_internal_arith_v_cvt_f16_u16_w64_gfx10,
       0x0000ffffU, 0x7c00U, 0x7c00U, 0x7c00U, overflow},
      {rj_internal_arith_v_cvt_f16_f32_w32_gfx10, rj_internal_arith_v_cvt_f16_f32_w64_gfx10,
       0x47ffe000U, 0x7c00U, 0x7c00U, 0x7c00U, overflow},
  };
  for (const Case &c : cases) {
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
          for (uint64_t dx10 : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)}) {
            for (uint64_t omod : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
                                  uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
              const uint64_t flags =
                  cpu | semantics | ieee | dx10 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
              const uint64_t mode = RJ_INTERNAL_ARITH_CVT_SDWA | omod;
              SCOPED_TRACE(::testing::Message()
                           << std::hex << c.source << '/' << cpu << '/' << semantics << '/' << ieee
                           << '/' << dx10 << '/' << omod);
              uint32_t source[64], result32[64], result64[64];
              for (int lane = 0; lane < 64; ++lane) {
                source[lane] = c.source;
                result32[lane] = result64[lane] = 0xdeadbeefU;
              }
              const uint32_t *a = source;
              uint32_t *d32 = result32, *d64 = result64;
              uint32_t status32 = 0x40, status64 = 0x40;
              ASSERT_EQ(c.w32(flags, 1, mode, d32, a, &status32), RJ_INTERNAL_ARITH_SUCCESS);
              ASSERT_EQ(c.w64(flags, 1ULL << 63, mode, d64, a, &status64),
                        RJ_INTERNAL_ARITH_SUCCESS);
              const uint32_t causes =
                  semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                          dx10 && !omod
                      ? c.causes
                      : 0;
              EXPECT_EQ(status32, 0x40u | causes);
              EXPECT_EQ(status64, 0x40u | causes);
              const uint32_t half = ieee || !omod                          ? c.unscaled
                                    : omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? c.mul2
                                                                           : c.div2;
              EXPECT_EQ(result32[0], half);
              EXPECT_EQ(result64[63], half);
              EXPECT_EQ(result32[1], 0xdeadbeefU);
            }
          }
        }
      }
    }
  }
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030):
// FP16_OVFL saturation, directed rounding, IEEE=0 sNaN pass-through vs IEEE=1 quieting, and SDWA
// exact mode 2 acceptance across CPU backends.
TEST(ConversionFloat16Gfx10, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx10, 0x8001f0, 0, 0x7f7fffff, 0, 0, d, 0x00007bffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx10, 0x1fa, 0, 0x7f7fffff, 0, 0, d, 0x00007bffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx10, 0x1f5, 0, 0xff7fffff, 0, 0, d, 0x0000fbffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f16_w32_gfx10, 0x1f0, 0, 0xd70f7c01, 0, 0, d, 0x7f802000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f16_w32_gfx10, 0x3f0, 0, 0xd70f7c01, 0, 0, d, 0x7fc02000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_i16_w32_gfx10, 0x1f5, 0, 0xd6a37fff, 0, 0, d, 0x00007800U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_i16_w32_gfx10, 0x1fa, 0, 0xd6a37fff, 0, 0, d, 0x000077ffU);
  // SDWA exact modes 2 and 3 are accepted on _gfx10.
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    uint32_t src[64], dst[64];
    for (int i = 0; i < 64; ++i) {
      src[i] = i % 2 ? 0x7c01U : 0x3c00U;
      dst[i] = 0xdeadbeefU;
    }
    const uint32_t *a = src;
    uint32_t *out = dst;
    uint32_t status = 0x10U;
    ASSERT_EQ(rj_internal_arith_v_cvt_f32_f16_w64_gfx10(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                  ~0ULL, RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2, out, a,
                  &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(dst[0], 0x40000000U);
    // gfx1010/gfx1030 captures: mul:2 does not quiet an F16 sNaN when IEEE is clear.
    EXPECT_EQ(dst[1], 0x7f802000U);
    EXPECT_EQ(status, 0x10U);
    // MODE.DX10_CLAMP suppresses the sNaN cause; clearing it reports INVALID.
    for (uint64_t dx10 : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)}) {
      status = 0x10U;
      ASSERT_EQ(rj_internal_arith_v_cvt_f32_f16_w64_gfx10(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | dx10, ~0ULL,
                    RJ_INTERNAL_ARITH_CVT_SDWA, out, a, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(dst[0], 0x3f800000U);
      EXPECT_EQ(dst[1], 0x7f802000U);
      EXPECT_EQ(status, 0x10U | (dx10 ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0U));
    }
  }
}

// MI300X (2026-11-24) captures: low-half 16-bit results zero-extend bit[31:16], HIGH_D preserves
// bit[15:0], FP16_OVFL saturates finite overflow, and F32_F16 quiets sNaNs only when IEEE is set.
TEST(ConversionFloat16Gfx942, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  rocjitsu::arith::test::expect_captured_conversion<1, 1>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx942, RJ_INTERNAL_ARITH_FP16_OVFL, 0x7f7fffffU, 0, 0, d,
      0x00007bffU);
  rocjitsu::arith::test::expect_captured_conversion<1, 1>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx942, 0, 0x7f7fffffU, 0, 0, d, 0x00007c00U);
  rocjitsu::arith::test::expect_captured_conversion_lane<1, 1>(
      rj_internal_arith_v_cvt_f16_f32_w32_gfx942,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP16_OVFL, RJ_INTERNAL_ARITH_ALU_HIGH_D,
      0x7f7fffffU, 0, 0, d, 0x7bffa5a5U);
  rocjitsu::arith::test::expect_captured_conversion<1, 1>(
      rj_internal_arith_v_cvt_f16_u16_w32_gfx942, RJ_INTERNAL_ARITH_FP16_OVFL, 0xed09ffffU, 0, 0, d,
      0x00007bffU);
  rocjitsu::arith::test::expect_captured_conversion<1, 1>(
      rj_internal_arith_v_cvt_i16_f16_w32_gfx942, 0, 0x1ec97bffU, 0, 0, d, 0x00007fffU);
  rocjitsu::arith::test::expect_captured_conversion<1, 1>(
      rj_internal_arith_v_cvt_u16_f16_w32_gfx942, 0, 0x457a7bffU, 0, 0, d, 0x0000ffe0U);
  rocjitsu::arith::test::expect_captured_conversion_lane<1, 1>(
      rj_internal_arith_v_cvt_f32_f16_w32_gfx942, 0, 0, 0xd70f7c01U, 0, 0, d, 0x7f802000U);
  rocjitsu::arith::test::expect_captured_conversion_lane<1, 1>(
      rj_internal_arith_v_cvt_f32_f16_w32_gfx942, RJ_INTERNAL_ARITH_FP_IEEE_MODE, 0, 0xd70f7c01U, 0,
      0, d, 0x7fc02000U);
}

// gfx1100 (W7900, mkm2) lanes, MODE words as captured (bit 8 DX10_CLAMP set, bit 9 IEEE as
// noted): hw1100-noieee (2026-09-25) for 0x1f0/0x100/0x8001f0, the Track C hw1100-wide corpus
// (2026-11-18) for round toward +inf (0x1f5) and -inf (0x1fa), and hw2-gfx1100 (2026-10-06) for
// IEEE set (0x3f0). FP16_OVFL saturates FP32 overflow to the largest finite half; directed
// rounding never overflows toward the opposite sign; RDNA3 applies mul:2 only when output
// denormals are flushed and IEEE is clear (0x100 scales 1.0 to 2.0, 0x1f0 does not); widening a
// signaling NaN keeps it signaling with IEEE clear and quiets it with IEEE set; F16 integer
// results saturate, map negative and NaN inputs to zero in the unsigned form, and write the low
// half, keeping the captured 0xa5a5 high half.
TEST(ConversionFloat16Gfx11, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x8001f0, 0, 0x7f7fffff, 0, 0, d, 0xa5a57bffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x8001f0, 0, 0xff7fffff, 0, 0, d, 0xa5a5fbffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x1f0, 0, 0x7f7fffff, 0, 0, d, 0xa5a57c00U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x1fa, 0, 0x7f7fffff, 0, 0, d, 0xa5a57bffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x1f5, 0, 0xff7fffff, 0, 0, d, 0xa5a5fbffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x100, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x3f800000, 0, 0, d,
      0xa5a54000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x1f0, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x3f800000, 0, 0, d,
      0xa5a53c00U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_f32_w32, 0x300, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x3f800000, 0, 0, d,
      0xa5a53c00U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f16_w32, 0x1f0, 0, 0xd70f7c01, 0, 0, d, 0x7f802000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f16_w32, 0x3f0, 0, 0xd70f7c01, 0, 0, d, 0x7fc02000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 32>(
      rj_internal_arith_v_cvt_f32_f16_w32, 0x100, 0, 0xba530001, 0, 0, d, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_i16_f16_w32, 0x1f0, 0, 0x1ec97bff, 0, 0, d, 0xa5a57fffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_i16_f16_w32, 0x1f0, 0, 0xb6877c00, 0, 0, d, 0xa5a57fffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_u16_f16_w32, 0x1f0, 0, 0x457a7bff, 0, 0, d, 0xa5a5ffe0U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_u16_f16_w32, 0x1f0, 0, 0xb6987c00, 0, 0, d, 0xa5a5ffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_u16_f16_w32, 0x1f0, 0, 0xfaadbc00, 0, 0, d, 0xa5a50000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_u16_f16_w32, 0x1f0, 0, 0x93c17e00, 0, 0, d, 0xa5a50000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_i16_w32, 0x1f5, 0, 0xd6a37fff, 0, 0, d, 0xa5a57800U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_f16_i16_w32, 0x1fa, 0, 0xd6a37fff, 0, 0, d, 0xa5a577ffU);
}

// Active SDWA scaling quiets widened NaNs and normalizes zero's sign with IEEE clear.
TEST(ConversionCvtF32F16W64Gfx11, SdwaOutput) {
  using namespace rocjitsu::arith::test;
  const uint32_t source_bits[] = {0x7c01U, 0xfc21U, 0x8000U, 1};
  const uint32_t expected[] = {0x7fc02000U, 0xffc42000U, 0, 0x34000000U};
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      uint32_t source[64], result[64];
      for (int lane = 0; lane < 64; ++lane) {
        source[lane] = source_bits[lane % 4];
      }
      const uint32_t *a = source;
      uint32_t *d = result;
      uint32_t status = 0x10;
      ASSERT_EQ(
          rj_internal_arith_v_cvt_f32_f16_w64(
              cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
              ~0ULL, RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(result[lane], expected[lane % 4]);
      }
      EXPECT_EQ(status, 0x10U);
    }
  }
}

// gfx1201 hardware-verified status for v_cvt_f16_{i,u}16: INX and OVF|INX, plus OMOD/CLAMP.
TEST(ConversionCvtF16IntGfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    bool is_unsigned;
    uint16_t input;
    uint32_t mode;
    uint32_t causes;
  } cases[] = {
      {false, 2048U, 0, 0},
      {false, 2049U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {false, 0x7fffU, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {false, 0x7fffU, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW},
      {false, 0x7fffU, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      {true, 2048U, 0, 0},
      {true, 2049U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {true, 65520U, 0, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {true, 65520U, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW},
      {true, 65520U, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &sample : cases) {
      Registers<2, 32> r;
      r.v[0][0] = sample.input;
      uint32_t status = 0x80U;
      auto fn = sample.is_unsigned ? rj_internal_arith_v_cvt_f16_u16_w32_gfx12
                                   : rj_internal_arith_v_cvt_f16_i16_w32_gfx12;
      ASSERT_EQ(fn(cpu | semantics, 1U, sample.mode, r.v[1], r.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | sample.causes);
    }
  }
}

// Check all 65,536 FP16 encodings against the TRAPSTS model calibrated on MI300X (gfx942, m300_w3a)
// and MI350X (gfx950, w4a + w5_p3) across 2,048 sampled inputs x 8 MODE presets per GPU:
// DX10_CLAMP == 1 suppresses TRAPSTS; otherwise V_CVT_{I16,U16}_F16 raise only INVALID (0x01)
// and INPUT_DENORM (0x02), with negative unflushed subnormals raising 0x01 and suppressing 0x02
// on V_CVT_U16_F16.
TEST(ConversionCvtInt16F16Cdna, TrapstsMatchesCalibratedModelAcrossAllHalfEncodings) {
  using namespace rocjitsu::arith::test;
  auto expected_causes = [](bool is_unsigned, uint16_t h, bool dx10_off, bool flush_in) {
    if (!dx10_off) {
      return uint32_t{0};
    }
    const uint16_t exp = (h >> 10) & 0x1fU;
    const uint16_t mant = h & 0x3ffU;
    const bool neg = (h & 0x8000U) != 0;
    const bool sub = exp == 0 && mant != 0;
    uint32_t ts = 0;
    if (!is_unsigned) {
      if (exp == 0x1fU || (!neg && h >= 0x7800U) || (neg && h > 0xf800U)) {
        ts |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
      }
      if (!flush_in && sub) {
        ts |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
      }
    } else {
      if (exp == 0x1fU || (neg && (exp > 0 || (!flush_in && sub)))) {
        ts |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
      }
      if (!flush_in && sub && !neg) {
        ts |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
      }
    }
    return ts;
  };

  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t sem = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (bool dx10_off : {false, true}) {
      for (bool flush_in : {false, true}) {
        const uint64_t flags = sem | (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
                               (flush_in ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
        for (int base = 0; base < 65536; base += 64) {
          uint32_t src[64], dst[64];
          const uint32_t *a = src;
          uint32_t *d = dst;
          for (int i = 0; i < 64; ++i) {
            src[i] = uint32_t(base + i);
          }
          for (int is_u = 0; is_u < 2; ++is_u) {
            uint32_t want = 0x80U;
            for (int i = 0; i < 64; ++i) {
              want |= expected_causes(is_u != 0, uint16_t(base + i), dx10_off, flush_in);
            }
            uint32_t ts942 = 0x80U, ts950 = 0x80U;
            auto fn942 = is_u ? rj_internal_arith_v_cvt_u16_f16_w64_gfx942
                              : rj_internal_arith_v_cvt_i16_f16_w64_gfx942;
            auto fn950 = is_u ? rj_internal_arith_v_cvt_u16_f16_w64_gfx950
                              : rj_internal_arith_v_cvt_i16_f16_w64_gfx950;
            ASSERT_EQ(fn942(flags, ~0ULL, 0, d, a, &ts942), RJ_INTERNAL_ARITH_SUCCESS);
            ASSERT_EQ(fn950(flags, ~0ULL, 0, d, a, &ts950), RJ_INTERNAL_ARITH_SUCCESS);
            ASSERT_EQ(ts942, want) << "base=" << base << " u=" << is_u;
            ASSERT_EQ(ts950, want) << "base=" << base << " u=" << is_u;
          }
        }
        // Pin individual boundary encodings with a single active lane (lane 0 and lane 63, while
        // all inactive lanes hold sNaN 0x7c01) so OR-ing adjacent lanes cannot mask boundary bugs
        // on 0.5 (0x3800), -32768 (0xf800), -32784 (0xf801), +32768 (0x7800), -1 (0xbc00), etc.
        const uint16_t kBoundaries[] = {
            0x0000U, 0x8000U, 0x0001U, 0x8001U, 0x03ffU, 0x83ffU, 0x0400U, 0x8400U, 0x3800U,
            0xb800U, 0x3c00U, 0xbc00U, 0x77ffU, 0x7800U, 0xf7ffU, 0xf800U, 0xf801U, 0x7bffU,
            0xfbffU, 0x7c00U, 0xfc00U, 0x7c01U, 0xfc01U, 0x7e00U, 0xfe00U,
        };
        for (uint16_t h : kBoundaries) {
          for (int active_lane : {0, 63}) {
            uint32_t src64[64], dst64[64];
            for (int i = 0; i < 64; ++i) {
              src64[i] = 0x7c01U; // Inactive lanes hold sNaN.
              dst64[i] = 0xdeadbeefU;
            }
            src64[active_lane] = h;
            const uint32_t *a64 = src64;
            uint32_t *d64 = dst64;
            const uint64_t mask = 1ULL << active_lane;
            for (int is_u = 0; is_u < 2; ++is_u) {
              const uint32_t want = expected_causes(is_u != 0, h, dx10_off, flush_in);
              uint32_t ts942 = 0U, ts950 = 0U;
              auto fn942 = is_u ? rj_internal_arith_v_cvt_u16_f16_w64_gfx942
                                : rj_internal_arith_v_cvt_i16_f16_w64_gfx942;
              auto fn950 = is_u ? rj_internal_arith_v_cvt_u16_f16_w64_gfx950
                                : rj_internal_arith_v_cvt_i16_f16_w64_gfx950;
              ASSERT_EQ(fn942(flags, mask, 0, d64, a64, &ts942), RJ_INTERNAL_ARITH_SUCCESS);
              ASSERT_EQ(fn950(flags, mask, 0, d64, a64, &ts950), RJ_INTERNAL_ARITH_SUCCESS);
              ASSERT_EQ(ts942, want)
                  << "h=0x" << std::hex << h << " lane=" << active_lane << " u=" << is_u;
              ASSERT_EQ(ts950, want)
                  << "h=0x" << std::hex << h << " lane=" << active_lane << " u=" << is_u;
            }
          }
        }
      }
    }
    // Check HIGH_A, ABS_A, NEG_A on single lanes, plus CLAMP/OMOD/DPP rejection and missing status.
    uint32_t src[32]{0x80010000U}, dst[32]{0xdeadbeefU};
    const uint32_t *a = src;
    uint32_t *d = dst;
    uint32_t ts = 0;
    ASSERT_EQ(rj_internal_arith_v_cvt_u16_f16_w32_gfx942(sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                                                         1U, RJ_INTERNAL_ARITH_ALU_HIGH_A, d, a,
                                                         &ts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(ts, uint32_t(RJ_INTERNAL_ARITH_EXCEPTION_INVALID));
    ts = 0;
    ASSERT_EQ(rj_internal_arith_v_cvt_u16_f16_w32_gfx942(
                  sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1U,
                  RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_ABS_A, d, a, &ts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(ts, uint32_t(RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM));
    ts = 0;
    ASSERT_EQ(rj_internal_arith_v_cvt_u16_f16_w32_gfx950(
                  sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1U,
                  RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_ABS_A |
                      RJ_INTERNAL_ARITH_ALU_NEG_A,
                  d, a, &ts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(ts, uint32_t(RJ_INTERNAL_ARITH_EXCEPTION_INVALID));

    for (uint64_t bad_mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
          uint64_t(RJ_INTERNAL_ARITH_DPP8)}) {
      dst[0] = 0xdeadbeefU;
      ts = 0x55U;
      EXPECT_EQ(rj_internal_arith_v_cvt_i16_f16_w32_gfx942(sem, 1U, bad_mod, d, a, &ts),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(dst[0], 0xdeadbeefU);
      EXPECT_EQ(ts, 0x55U);
    }
    EXPECT_EQ(rj_internal_arith_v_cvt_i16_f16_w32_gfx942(sem, 1U, 0, d, a, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(rj_internal_arith_v_cvt_i16_f16_w32_gfx942(sem, 0U, 0, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
  }
}
