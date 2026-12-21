// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx1150 dense WMMA dispatch in both waves, including packed halves and integer formats.
#include "rdna_matrix_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include <array>
#include <cstdint>
#include <gtest/gtest.h>

namespace rocjitsu::matrix_test {
namespace {
// gfx1151 results with MODE 0x2fa (round down, denormals enabled).
TEST(Gfx1150Wmma, StrictIntermediateRoundingAndSaturation) {
  constexpr struct {
    uint32_t encoding, sources, a, b, result;
  } cases[] = {
      // FP32 C = inline 1. Each pair contributes 2^-24 + 2^-26 and rounds up one ULP.
      {0xcc404000, 0x1bca2108, 0x08000c00, 0x08000c00, 0x3f800008},
      {0xcc414000, 0x1bca2108, 0x39003980, 0x39003980, 0x3f800008},
      // High-half C = inline 1. FP16 rounds upward from just above a midpoint.
      // BF16 discards three quarters of an ULP at every step.
      {0xcc426000, 0x1bca2108, 0x08001000, 0x08003c00, 0x3c08beef},
      {0xcc436000, 0x1bca2108, 0x00003bc0, 0x00003f80, 0x3f80beef},
      // Signed IU8 pairs and IU4 quartets saturate before the next negative group.
      {0xcc44c000, 0x7c622108, 0xffff0101, 0x01010101, 0x7ffffffd},
      {0xcc45c000, 0x7c622108, 0x88887777, 0x77777777, 0x7fffff03},
  };
  for (uint32_t width : {32, 64}) {
    for (const auto &test : cases) {
      // D=v0, A=v8, B=v16 and integer C=v24.
      const auto input = uniform_input({0xdeadbeef, test.a, test.b, 0x7fffffff, 0});
      check(IsaFamily::Rdna3_5, width, {test.encoding, test.sources}, 0x2fa, input,
            {{0, test.result}, {255, test.result}}, 256,
            amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus);
    }
  }
}

// Integral products isolate operand/half selection; existing Gfx11Dot2 fixtures cover rounding.
TEST(Gfx1150Wmma, FloatingFormatsAndPackedHalves) {
  {
    for (uint32_t width : {32, 64}) {
      for (bool bf16 : {false, true}) {
        const auto input =
            uniform_input({bf16 ? 0x40003f80U : 0x40003c00U, bf16 ? 0x3f803f80U : 0x3c003c00U,
                           0x40400000U, 0xdeadbeefU, 0});
        const auto opcode =
            bf16 ? rdna3_5::kVWmmaF3216x16x16Bf16Vop3p : rdna3_5::kVWmmaF3216x16x16F16Vop3p;
        const auto words = rdna3_5::build_vop3p(
            opcode, {.vdst = 24, .src0 = 256, .src1 = 264, .src2 = 272, .op_sel_hi = 3});
        // Eight (1+2) DOT2 products plus the FP32 accumulator 3 give 27.
        check(rocjitsu::IsaFamily::Rdna3_5, width, words, 0xf0, input,
              {{0, 0x41d80000U}, {255, 0x41d80000U}}, 256, amdgpu::ArithmeticSemantics::Loose);
        for (bool high : {false, true}) {
          auto packed = input;
          for (int reg = 16; reg < 24; ++reg) {
            packed[reg].fill(bf16 ? 0x40804040U : 0x44004200U); // (3,4).
          }
          const auto packed_opcode =
              bf16 ? rdna3_5::kVWmmaBf1616x16x16Bf16Vop3p : rdna3_5::kVWmmaF1616x16x16F16Vop3p;
          const auto packed_words =
              rdna3_5::build_vop3p(packed_opcode, {.vdst = 24,
                                                   .op_sel = uint8_t(high ? 4 : 0),
                                                   .src0 = 256,
                                                   .src1 = 264,
                                                   .src2 = 272,
                                                   .op_sel_hi = 3});
          const uint32_t value = bf16 ? (high ? 0x41e0U : 0x41d8U) : (high ? 0x4f00U : 0x4ec0U);
          const uint32_t expected = high ? (value << 16) | 0xbeefU : 0xdead0000U | value;
          check(rocjitsu::IsaFamily::Rdna3_5, width, packed_words, 0xf0, packed,
                {{0, expected}, {255, expected}}, 256, amdgpu::ArithmeticSemantics::Loose);
        }
      }
    }
  }
}

// Signed INT8/INT4 factors must use their own packing, at either wave width.
TEST(Gfx1150Wmma, IntegerFormats) {
  {
    for (uint32_t width : {32, 64}) {
      for (bool iu4 : {false, true}) {
        const auto input = uniform_input(
            {iu4 ? 0xffffffffU : 0x81818181U, iu4 ? 0x22222222U : 0x02020202U, 0, 0xdeadbeefU, 0});
        const auto opcode =
            iu4 ? rdna3_5::kVWmmaI3216x16x16Iu4Vop3p : rdna3_5::kVWmmaI3216x16x16Iu8Vop3p;
        const auto words = rdna3_5::build_vop3p(
            opcode, {.vdst = 24, .src0 = 256, .src1 = 264, .src2 = 272, .op_sel_hi = 3, .neg = 3});
        const uint32_t expected = iu4 ? uint32_t(-32) : uint32_t(-4064);
        check(rocjitsu::IsaFamily::Rdna3_5, width, words, 0xf0, input,
              {{0, expected}, {255, expected}}, 256, amdgpu::ArithmeticSemantics::Loose);
      }
    }
  }
}
} // namespace
} // namespace rocjitsu::matrix_test
