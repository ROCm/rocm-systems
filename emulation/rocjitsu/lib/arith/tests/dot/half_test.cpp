// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for DOT2 with FP16/BF16 accumulators and results.

#include "common/conversion64_reference.h"
#include "common/floating_point.h"
#include "common/half_reference.h"
#include "common/nonuniform.h"
#include "common/wave.h"
#include "dot/helpers.h"
#include "rj_arith/detail/rj_arith_dot.h"
#include <bit>
#include <vector>

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Decode FP16/BF16 dot input bits with source modifiers and the format's denormal policy.
template <bool Bf16> double half_dot_input(uint16_t bits, uint32_t instruction_flags) {
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    bits &= 0x7fff;
  }
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    bits ^= 0x8000;
  }
  if constexpr (Bf16) {
    if (!(bits & 0x7f80)) {
      bits &= 0x8000;
    }
    return bf16_value(bits);
  } else {
    return half_value(bits);
  }
}

// Packed FP16/BF16 DOT2 is elementwise, so each destination lane must depend on
// its own source lanes alone. The per-instruction witnesses above write one
// value into every lane and the loose fixture keeps its special encodings in a
// fixed low-lane window. Perturb one
// source lane at a time on fully non-uniform operands and require every other
// lane to stay bit-identical, at every semantics mode and CPU level.
template <int Lanes, bool Bf16, typename Call> void check_half_dot_simd(Call call) {
  constexpr uint32_t modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                 RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_A |
                                 RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
                                 RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_HIGH_D;
  const std::vector<uint64_t> flag_cases = dot_instruction_flag_cases(modifiers);
  int sample = 0;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (uint64_t instruction_flags : flag_cases) {
        // Skip the DPP cases: routed sources deliberately cross lanes.
        if (instruction_flags & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)) {
          continue;
        }
        ++sample;
        Registers<4, Lanes> input = nonuniform_dot_inputs<16, Bf16, true, Lanes>(sample);
        uint64_t flags = cpu | semantics | (sample % 2 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << instruction_flags);
        // Irregular masks: no 16-lane group and no wave64 half repeats another.
        const auto exec_mask = WaveMask<Lanes>(nonuniform_exec_mask<Lanes>(sample));
        expect_exec_mask(
            input, exec_mask,
            [&](Registers<4, Lanes> &r, WaveMask<Lanes> mask) {
              uint32_t status = 0x80000055U;
              ASSERT_EQ(
                  call(flags, mask, instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x80000055U);
            },
            3);
        // Isolate every lane; irregular EXEC coverage is checked separately above.
        expect_lane_isolation(
            input,
            [&](Registers<4, Lanes> &r) {
              uint32_t status = 0x80000055U;
              ASSERT_EQ(call(flags, ~WaveMask<Lanes>(0), instruction_flags, r.v[3], r.v[0], r.v[1],
                             r.v[2], &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
            },
            {0, 1, 2}, /*destination=*/3, /*destination_count=*/1);
      }
    }
  }
}

// Check 16-bit dot accumulation, packing, and source modifiers for the supplied entry point.
template <int Lanes, bool Bf16, bool Gfx11, typename Call> void check_half_dot(Call call) {
  check_half_dot_simd<Lanes, Bf16>(call);
  // Selected gfx1100/gfx1201 witnesses from rocjitsu #13691 distinguish
  // the two accumulator floors without a large fixture corpus.
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      Registers<4, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        r.v[0][lane] = Bf16 ? 0x0cca8580U : 0x3e006400U;
        r.v[1][lane] = Bf16 ? 0x2f01c580U : 0x3c003c00U;
        r.v[2][lane] = Bf16 ? 0x00008005U : 0x00008001U;
      }
      uint32_t status = 0x55;
      ASSERT_EQ(
          call(cpu | semantics, ~WaveMask<Lanes>(0), 0, r.v[2], r.v[0], r.v[1], r.v[2], &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x55U);
      for (int lane = 0; lane < Lanes; ++lane) {
        EXPECT_EQ(r.v[2][lane], Bf16 ? (Gfx11 ? 0x0b80U : 0x0b7fU) : (Gfx11 ? 0x6402U : 0x6401U));
      }
    }
  }
  // The packed FP16 accumulator floor only changes a result when C and both
  // products sit below it, which neither the random nor the stored corpus
  // reaches. Here 2^-13 * 2^-12 is exactly half of the smallest FP16
  // subnormal, so the floor decides whether the 2^-24 * 2^-24 product survives
  // to break the tie. Results are the inherited scalar model's (rocjitsu
  // #13691); gfx12 aligns C differently and keeps none of them.
  {
    struct TinyCase {
      uint32_t a, b, c, expected;
    };
    const TinyCase tiny[] = {
        {0x08000001U, 0x0c000001U, 0x00000000U, Bf16 ? 0x0000U : (Gfx11 ? 0x0000U : 0x0000U)},
        {0x08000001U, 0x8c000001U, 0x00000000U, Bf16 ? 0x0000U : (Gfx11 ? 0x8001U : 0x0000U)},
        {0x08000001U, 0x0c000001U, 0x00000001U, Bf16 ? (Gfx11 ? 0x0000U : 0x0001U) : 0x0002U},
    };
    for (uint64_t cpu : supported_cpu_levels()) {
      for (const TinyCase &c : tiny) {
        Registers<4, Lanes> r;
        for (int lane = 0; lane < Lanes; ++lane) {
          r.v[0][lane] = c.a;
          r.v[1][lane] = c.b;
          r.v[2][lane] = c.c;
          r.v[3][lane] = 0xa5a5a5a5U;
        }
        uint32_t status = 0x55;
        SCOPED_TRACE(::testing::Message() << cpu << '/' << c.a << '/' << c.b << '/' << c.c);
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, ~WaveMask<Lanes>(0), 0,
                       r.v[3], r.v[0], r.v[1], r.v[2], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(r.v[3][lane], 0xa5a50000U | c.expected);
        }
      }
    }
  }
  auto input = dot2_inputs<Lanes, Bf16, true>();
  // A finite overflow witness distinguishes FP16_OVFL from infinity input.
  uint16_t largest = Bf16 ? 0x7f7f : 0x7bff, one = Bf16 ? 0x3f80 : 0x3c00;
  input.v[0][0] = largest | (uint32_t(largest) << 16);
  input.v[1][0] = one | (uint32_t(one) << 16);
  input.v[2][0] = 0;
  // The fixed BF16 policy flushes these inputs regardless of guest flags.
  input.v[0][1] = 0x00010001U;
  input.v[1][1] = one | (uint32_t(one) << 16);
  input.v[2][1] = 0;
  if constexpr (Bf16) {
    // Normal inputs producing a subnormal result must flush on BF16 DOT2.
    input.v[0][12] = 0x00000080U;
    input.v[1][12] = 0x3f003f00U;
    input.v[2][12] = 0;
  }
  // SIMD-width boundaries: signed zero, signaling payload, and minimum normal
  // operands on both sides of an AVX2/AVX512 block boundary.
  for (int lane : {7, 8, 15, 16}) {
    uint16_t value = lane == 7   ? 0x8000
                     : lane == 8 ? (Bf16 ? 0x7f81 : 0x7c01)
                                 : (Bf16 ? 0x0080 : 0x0400);
    input.v[0][lane] = uint32_t(value) * 0x10001U;
    input.v[1][lane] = uint32_t(one) * 0x10001U;
    input.v[2][lane] = 0;
  }
  check_loose_dot<Lanes, false, true>(
      call, input,
      [](uint32_t actual, uint32_t a, uint32_t b, uint32_t c, uint32_t old, uint64_t flags,
         uint32_t instruction_flags) {
        int shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
        uint32_t keep = ~(0xffffU << shift);
        EXPECT_EQ(actual & keep, old & keep);
        double sum = half_dot_input<Bf16>(
            uint16_t(c >> (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0)),
            instruction_flags >> 2);
        for (int half = 0; half < 2; ++half) {
          sum += half_dot_input<Bf16>(uint16_t(a >> (16 * half)), instruction_flags) *
                 half_dot_input<Bf16>(uint16_t(b >> (16 * half)), instruction_flags >> 1);
        }
        if constexpr (Bf16) {
          uint16_t result = uint16_t(actual >> shift);
          if (!(result & 0x7f80)) {
            EXPECT_EQ(result & 0x7fff, 0); // Do not hide a flushing failure in atol.
          }
        }
        float expected;
        if constexpr (Bf16) {
          uint16_t rounded =
              uint16_t(conversion_reencode(std::bit_cast<uint32_t>(float(sum)), 23, 127, 7, 127));
          if (!(rounded & 0x7f80)) {
            rounded &= 0x8000;
          }
          expected = bf16_value(rounded);
        } else {
          expected = float(half_value(half_bits(sum, flags & RJ_INTERNAL_ARITH_FP16_OVFL)));
        }
        float value =
            Bf16 ? bf16_value(uint16_t(actual >> shift)) : f16_value(uint16_t(actual >> shift));
        expect_f32(std::bit_cast<uint32_t>(value), expected, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                   /*atol=*/Bf16 ? 0x1p-126 : 0x1p-24, /*rtol=*/Bf16 ? 4e-3 : 1e-3);
      },
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
          RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
          RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_HIGH_D,
      true,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
}

// Every modifier the packed DOT2 entry points accept.
constexpr uint32_t half_dot_modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                        RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_A |
                                        RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
                                        RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_HIGH_D;

// Differential coverage of the packed SIMD kernels against the unchanged
// inherited scalar model; the stored witnesses above remain the oracle.
// Exact packed DOT2 must agree bit for bit at every CPU level.
template <int Lanes, bool Bf16, typename Call> void check_half_dot_exact_simd(Call call) {
  std::minstd_rand random;
  auto word = [&] { return uint32_t(random() >> 7) ^ (uint32_t(random() >> 7) << 16); };
  // Exponent-saturated halves make NaN, infinity and invalid products common
  // enough to exercise the scalar repair of exceptional vector lanes.
  auto special_word = [&] {
    constexpr uint32_t exponent = Bf16 ? 0x7f80 : 0x7c00;
    return (word() & ~(uint32_t(exponent) * 0x10001U)) | (exponent * 0x10001U);
  };
  auto cpus = supported_cpu_levels();
  for (int scenario = 0; scenario < 192; ++scenario) {
    Registers<4, Lanes> input;
    for (int reg = 0; reg < 4; ++reg) {
      for (int lane = 0; lane < Lanes; ++lane) {
        input.v[reg][lane] = scenario % 3 == 0 && lane % 3 == reg % 3 ? special_word() : word();
      }
    }
    uint64_t instruction_flags = word() & half_dot_modifiers;
    if (scenario % 4 == 0) {
      instruction_flags |= dpp_modes[1];
    }
    auto exec_mask = exec_mask_for_case<Lanes>(scenario % 5);
    int aliasing_offset = scenario % 4;
    for (uint64_t overflow : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP16_OVFL)}) {
      uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | overflow;
      auto reference = input;
      uint32_t status = 0x80000055U;
      ASSERT_EQ((invoke_dot<false, true>(call, flags, exec_mask, instruction_flags,
                                         reference.v[aliasing_offset], reference.v[0],
                                         reference.v[1], reference.v[2], &status)),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (uint64_t cpu : cpus) {
        auto actual = input;
        SCOPED_TRACE(::testing::Message() << scenario << '/' << cpu << '/' << overflow);
        ASSERT_EQ((invoke_dot<false, true>(call, cpu | flags, exec_mask, instruction_flags,
                                           actual.v[aliasing_offset], actual.v[0], actual.v[1],
                                           actual.v[2], &status)),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          ASSERT_EQ(actual.v[aliasing_offset][lane], reference.v[aliasing_offset][lane]) << lane;
        }
        actual.expect_preserved(input, aliasing_offset, 1);
        EXPECT_EQ(status, 0x80000055U);
      }
    }
  }
}

} // namespace

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2F16F16W32Gfx11, Arithmetic) {
  check_half_dot<32, false, true>(rj_internal_arith_v_dot2_f16_f16_w32);
  check_half_dot_exact_simd<32, false>(rj_internal_arith_v_dot2_f16_f16_w32);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2F16F16W32Gfx12, Arithmetic) {
  check_half_dot<32, false, false>(rj_internal_arith_v_dot2_f16_f16_w32_gfx12);
  check_half_dot_exact_simd<32, false>(rj_internal_arith_v_dot2_f16_f16_w32_gfx12);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2Bf16Bf16W32Gfx11, Arithmetic) {
  check_half_dot<32, true, true>(rj_internal_arith_v_dot2_bf16_bf16_w32);
  check_half_dot_exact_simd<32, true>(rj_internal_arith_v_dot2_bf16_bf16_w32);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2Bf16Bf16W32Gfx12, Arithmetic) {
  check_half_dot<32, true, false>(rj_internal_arith_v_dot2_bf16_bf16_w32_gfx12);
  check_half_dot_exact_simd<32, true>(rj_internal_arith_v_dot2_bf16_bf16_w32_gfx12);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2F16F16W64Gfx11, Arithmetic) {
  check_half_dot<64, false, true>(rj_internal_arith_v_dot2_f16_f16_w64);
  check_half_dot_exact_simd<64, false>(rj_internal_arith_v_dot2_f16_f16_w64);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2F16F16W64Gfx12, Arithmetic) {
  check_half_dot<64, false, false>(rj_internal_arith_v_dot2_f16_f16_w64_gfx12);
  check_half_dot_exact_simd<64, false>(rj_internal_arith_v_dot2_f16_f16_w64_gfx12);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2Bf16Bf16W64Gfx11, Arithmetic) {
  check_half_dot<64, true, true>(rj_internal_arith_v_dot2_bf16_bf16_w64);
  check_half_dot_exact_simd<64, true>(rj_internal_arith_v_dot2_bf16_bf16_w64);
}

// Check 16-bit dot accumulation, packing, and source modifiers.
TEST(Dot2Bf16Bf16W64Gfx12, Arithmetic) {
  check_half_dot<64, true, false>(rj_internal_arith_v_dot2_bf16_bf16_w64_gfx12);
  check_half_dot_exact_simd<64, true>(rj_internal_arith_v_dot2_bf16_bf16_w64_gfx12);
}
