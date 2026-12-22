// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Dense FP8/BF8 arithmetic, mixed formats, and FP16/BF16 packed accumulators.
#include "fixtures/float_dot/rdna_f16_samples.h"
#include "fixtures/float_dot/rdna_f8_samples.h"
#include "rdna_matrix_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/data_types.h"
#include <bit>
#include <random>
using namespace rocjitsu;
using namespace rocjitsu::matrix_test;

TEST(RdnaWmmaFloat, NativeF8Arithmetic) {
  // FP8_FP8, wave64: finite nonuniform inputs and D overlapping A.
  check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc464000u, 0x1c421100u}, 0x000000f0u,
        float_input(64, 8, false, /*gfx12=*/true), kWmmaFp8);
  // BF8_BF8, wave32: finite nonuniform inputs and D overlapping B.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc494008u, 0x1c421100u}, 0x000000f0u,
        float_input(32, 8, true, /*gfx12=*/true), kWmmaBf8);
  // FP8_BF8: the two operand formats must not be interchanged.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc474018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0x013840b8u, 0x407b3c01u, 0xbf000000u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0x486001e0u}, {255, 0x486001e0u}});
  // BF8_FP8: the two operand formats must not be interchanged.
  check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc484018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0x013c40bcu, 0x407e3801u, 0xbf000000u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0x44e0efc1u}, {255, 0x44e0efc1u}});
  // FP8 NaN factors in mixed-format WMMA use the factor-NaN payload.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc474018u, 0x1c421100u}, 0xf0,
        uniform_input({0x7f7f7f7fu, 0x3c3c3c3cu, 0, 0, 0}), {{0, 0xffc00a3du}, {255, 0xffc00a3du}});
  // BF8 infinity times zero takes precedence over the accumulator NaN.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc494018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0x7c7c7c7cu, 0x00000000u, 0xffc54321u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0xffc00a3du}, {255, 0xffc00a3du}});
  // Both infinity-cancellation branches use the factor-NaN payload.
  for (uint32_t width : {32, 64}) {
    check(rocjitsu::IsaFamily::Rdna4, width, {0xcc494018u, 0x1c421100u}, 0xf0,
          uniform_input({0x7c7c7c7cu, 0x3cbc3cbcu, 0x3f800000u, 0, 0}),
          {{0, 0xffc00a3du}, {255, 0xffc00a3du}});
    check(rocjitsu::IsaFamily::Rdna4, width, {0xcc494018u, 0x1c421100u}, 0xf0,
          uniform_input({0x7c7c7c7cu, 0x3c3c3c3cu, 0xff800000u, 0, 0}),
          {{0, 0xffc00a3du}, {255, 0xffc00a3du}});
  }
  // Native FP8/BF8 ignores C NEG and ABS, unlike F16/BF16 WMMA.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc464018u, 0x9c421100u}, 0xf0,
        uniform_input({0x38383838u, 0x38383838u, 0x3f800000u, 0, 0}),
        {{0, 0x41880000u}, {255, 0x41880000u}});
  check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc464418u, 0x1c421100u}, 0xf0,
        uniform_input({0x38383838u, 0x38383838u, 0xbf800000u, 0, 0}),
        {{0, 0x41700000u}, {255, 0x41700000u}});
}

TEST(RdnaWmmaFloat, PackedHalvesAndAccumulator) {
  Registers input = float_input(64, 16, false, /*gfx12=*/false);
  check(rocjitsu::IsaFamily::Rdna3, 64, {0xcc426018u, 0x1c421100u}, 0xf0, input, kWmmaF16Gfx11High);
  // RDNA3 FP16: write the low half and preserve the other destination half.
  check(rocjitsu::IsaFamily::Rdna3, 32, {0xcc424018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0xbc003c00u, 0x42004000u, 0xc0003c00u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0x1357c700u}, {255, 0x1357c700u}});
  // RDNA3 FP16: write the high half and preserve the other destination half.
  check(rocjitsu::IsaFamily::Rdna3, 32, {0xcc426018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0xbc003c00u, 0x42004000u, 0xc0003c00u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0xc9009bdfu}, {255, 0xc9009bdfu}});
  // RDNA3 BF16 flushes C on input, before adding one minimum-normal product.
  Registers tiny_c = uniform_input({0, 0, 0x007f007fu, 0x13579bdfu, 0});
  for (uint32_t lane = 0; lane < 32; ++lane) {
    tiny_c[0][lane] = 0x00000080u;
    tiny_c[8][lane] = 0x00003f80u;
  }
  check(rocjitsu::IsaFamily::Rdna3, 32, {0xcc434018u, 0x1c421100u}, 0xf0, tiny_c,
        {{0, 0x13570080u}, {255, 0x13570080u}});
  // RDNA4 BF16: zero products preserve the subnormal packed accumulator.
  check(rocjitsu::IsaFamily::Rdna4, 64, {0xcc434018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0x00000000u, 0x00000000u, 0x00010001u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0x00010001u}, {127, 0x00010001u}}, 128);
  // BF16 factors with FP32 accumulation use distinct raw encodings from FP16.
  check(rocjitsu::IsaFamily::Rdna4, 32, {0xcc414018u, 0x1c421100u}, 0x000000f0u,
        uniform_input({0xbf803f80u, 0x40404000u, 0xbf000000u, 0x13579bdfu, 0xeeddc988u}),
        {{0, 0xc1080000u}, {255, 0xc1080000u}});
}

TEST(RdnaWmmaFloat, Rdna4DenseLayoutsMatchScalarProduct) {
  enum class Format { F32, F16, Bf16, Fp8, Bf8 };
  const auto encode = [](Format format, int value) -> uint32_t {
    switch (format) {
    case Format::F32:
      return std::bit_cast<uint32_t>(static_cast<float>(value));
    case Format::F16:
      return util::f32_to_f16(static_cast<float>(value));
    case Format::Bf16:
      return util::f32_to_bf16_rne(static_cast<float>(value));
    case Format::Fp8: {
      constexpr uint8_t values[]{0xc4, 0xc0, 0xb8, 0, 0x38, 0x40, 0x44};
      return values[value + 3];
    }
    case Format::Bf8: {
      constexpr uint8_t values[]{0xc2, 0xc0, 0xbc, 0, 0x3c, 0x40, 0x42};
      return values[value + 3];
    }
    }
    return 0;
  };
  struct Case {
    uint16_t opcode;
    Format a_format, b_format, acc_format;
  };
  using enum Format;
  using namespace rocjitsu::rdna4;
  constexpr Case cases[] = {
      {kVWmmaF3216x16x16F16Vop3p, F16, F16, F32},
      {kVWmmaF3216x16x16Bf16Vop3p, Bf16, Bf16, F32},
      {kVWmmaF1616x16x16F16Vop3p, F16, F16, F16},
      {kVWmmaBf1616x16x16Bf16Vop3p, Bf16, Bf16, Bf16},
      {kVWmmaF3216x16x16Fp8Fp8Vop3p, Fp8, Fp8, F32},
      {kVWmmaF3216x16x16Fp8Bf8Vop3p, Fp8, Bf8, F32},
      {kVWmmaF3216x16x16Bf8Fp8Vop3p, Bf8, Fp8, F32},
      {kVWmmaF3216x16x16Bf8Bf8Vop3p, Bf8, Bf8, F32},
  };
  std::array<std::array<int, 16>, 16> matrix_a{}, matrix_b{}, accumulator{};
  // Small integer inputs keep every product and sum exactly representable.
  std::mt19937 random;
  for (auto &row : matrix_a) {
    for (auto &value : row) {
      value = static_cast<int>(random() % 7) - 3;
    }
  }
  for (auto &row : matrix_b) {
    for (auto &value : row) {
      value = static_cast<int>(random() % 5) - 2;
    }
  }
  for (auto &row : accumulator) {
    for (auto &value : row) {
      value = static_cast<int>(random() % 9) - 4;
    }
  }

  for (const auto &[opcode, a_format, b_format, acc_format] : cases) {
    for (uint32_t width : {32, 64}) {
      const uint32_t slots = 256 / width;
      const uint32_t factor_bits = a_format == Fp8 || a_format == Bf8 ? 8 : 16;
      const uint32_t acc_bits = acc_format == F32 ? 32 : 16;
      const uint32_t words_per_lane = slots * acc_bits / 32;
      Registers input{};
      std::array<Sample, 256> expected{};
      for (uint32_t lane = 0; lane < width; ++lane) {
        const uint32_t coord = lane % 16;
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const uint32_t reduction_index = slot + slots * (lane / 16);
          const uint32_t factor_bit = slot * factor_bits;
          input[factor_bit / 32][lane] |= encode(a_format, matrix_a[coord][reduction_index])
                                          << (factor_bit % 32);
          input[8 + factor_bit / 32][lane] |= encode(b_format, matrix_b[reduction_index][coord])
                                              << (factor_bit % 32);
          const uint32_t row = slot + 8 * ((lane >> 4) & 1) + 4 * (lane >> 5);
          const uint32_t acc_bit = slot * acc_bits;
          const uint32_t word = (acc_bit / 32) * width + lane;
          input[16 + acc_bit / 32][lane] |= encode(acc_format, accumulator[row][coord])
                                            << (acc_bit % 32);
          int sum = accumulator[row][coord];
          for (uint32_t product_index = 0; product_index < 16; ++product_index) {
            sum += matrix_a[row][product_index] * matrix_b[product_index][coord];
          }
          expected[word].word = word;
          expected[word].bits |= encode(acc_format, sum) << (acc_bit % 32);
        }
      }
      // The dot product alone cannot detect the same K permutation in both
      // operands. Check the packed register image against the layout helper.
      const uint32_t factor_mask = (1u << factor_bits) - 1;
      for (uint32_t coord = 0; coord < 16; ++coord) {
        for (uint32_t k = 0; k < 16; ++k) {
          const auto loc = amdgpu::gfx12_wmma_input_loc<16, 16>(width, coord, k, factor_bits);
          const uint32_t shift = loc.sub_element * factor_bits;
          SCOPED_TRACE(testing::Message() << "wave=" << width << " coord=" << coord << " k=" << k);
          EXPECT_EQ((input[loc.vgpr_offset][loc.lane] >> shift) & factor_mask,
                    encode(a_format, matrix_a[coord][k]));
          EXPECT_EQ((input[8 + loc.vgpr_offset][loc.lane] >> shift) & factor_mask,
                    encode(b_format, matrix_b[k][coord]));
        }
      }
      const auto words = build_vop3p(
          opcode,
          {.vdst = 24, .opsel_hi_2 = 1, .src0 = 256, .src1 = 264, .src2 = 272, .opsel_hi = 3});
      check(IsaFamily::Rdna4, width, {words[0], words[1]}, 0xf0, input,
            std::span<const Sample>(expected).first(words_per_lane * width),
            words_per_lane * width);
    }
  }
}

TEST(RdnaWmmaFloat, Rdna3PackedWmmaPreservesUnselectedHalf) {
  constexpr uint32_t canary = 0x2a003400;
  for (bool bfloat : {false, true}) {
    const auto encode = bfloat ? util::f32_to_bf16_rne : util::f32_to_f16;
    const uint16_t opcode =
        bfloat ? rdna3::kVWmmaBf1616x16x16Bf16Vop3p : rdna3::kVWmmaF1616x16x16F16Vop3p;
    for (uint32_t width : {32, 64}) {
      for (bool tied : {false, true}) {
        for (uint8_t high : {0, 1}) {
          SCOPED_TRACE(testing::Message()
                       << "bf16=" << bfloat << " tied=" << tied << " opsel=" << unsigned(high));
          Registers input{};
          std::array<Sample, 256> expected{};
          for (uint32_t lane = 0; lane < width; ++lane) {
            // Each factor contributes exactly one per product. The input C
            // halves and neighboring D half vary independently of that sum.
            const uint32_t one = encode(1.0f);
            for (uint32_t reg = 0; reg < 8; ++reg) {
              input[reg][lane] = one | (one << 16);
              input[8 + reg][lane] = one | (one << 16);
            }
            for (uint32_t reg = 0; reg < 256 / width; ++reg) {
              const int low = static_cast<int>((lane + reg) % 7) - 3;
              const int upper = static_cast<int>((lane + 3 * reg) % 11) - 5;
              const uint32_t c = uint32_t(encode(static_cast<float>(low))) |
                                 (uint32_t(encode(static_cast<float>(upper))) << 16);
              input[16 + reg][lane] = c;
              const uint32_t d = tied ? c : canary;
              input[24 + reg][lane] = d;
              const uint32_t shift = 16 * high;
              const uint32_t result = encode(static_cast<float>(16 + (high ? upper : low)));
              const uint32_t word = reg * width + lane;
              expected[word] = {word, (d & ~(0xffffu << shift)) | (result << shift)};
            }
          }
          const auto words =
              rdna3::build_vop3p(opcode, {.vdst = 24,
                                          .op_sel = static_cast<uint8_t>(4 * high),
                                          .op_sel_hi_2 = 1,
                                          .src0 = 256,
                                          .src1 = 264,
                                          .src2 = static_cast<uint16_t>(tied ? 280 : 272),
                                          .op_sel_hi = 3});
          check(IsaFamily::Rdna3, width, {words[0], words[1]}, 0xf0, input, expected);
        }
      }
    }
  }
}
