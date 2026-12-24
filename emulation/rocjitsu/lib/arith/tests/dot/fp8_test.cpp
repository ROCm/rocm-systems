// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP8/BF8 DOT4 arithmetic.

#include "common/floating_point.h"
#include "common/fp8_conversion_reference.h"
#include "common/nonuniform.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "dot/helpers.h"
#include "rj_arith/detail/rj_arith_dot.h"
#include <bit>
#include <vector>

#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

// FP8/BF8 DOT4 is elementwise, so each destination lane must depend on its own
// source lanes alone. The exact witness below writes a single word into every
// lane and the subnormal fixture populates byte slot 0 only, so a backend that
// decoded one lane and republished it across the vector
// could pass. Perturb one source lane at a time on operands whose lanes and
// byte slots all differ, and require every other lane to stay bit-identical.
template <int Lanes, bool Bf8A, bool Bf8B, typename Call> void check_fp8_dot_simd(Call call) {
  constexpr uint32_t modifiers = RJ_INTERNAL_ARITH_DOT_ABS_C | RJ_INTERNAL_ARITH_DOT_NEG_C |
                                 RJ_INTERNAL_ARITH_DOT_LO_A_HIGH | RJ_INTERNAL_ARITH_DOT_LO_B_HIGH |
                                 RJ_INTERNAL_ARITH_DOT_HI_A_LOW | RJ_INTERNAL_ARITH_DOT_HI_B_LOW;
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
        Registers<4, Lanes> input = nonuniform_dot_inputs<8, Bf8A, false, Lanes, Bf8B>(sample);
        const auto exec_mask = WaveMask<Lanes>(nonuniform_exec_mask<Lanes>(sample));
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << instruction_flags);
        expect_exec_mask(
            input, exec_mask,
            [&](Registers<4, Lanes> &r, WaveMask<Lanes> mask) {
              ASSERT_EQ(
                  call(cpu | semantics, mask, instruction_flags, r.v[3], r.v[0], r.v[1], r.v[2]),
                  RJ_INTERNAL_ARITH_SUCCESS);
            },
            3);
        // Isolate every lane; irregular EXEC coverage is checked separately above.
        expect_lane_isolation(
            input,
            [&](Registers<4, Lanes> &r) {
              ASSERT_EQ(call(cpu | semantics, ~WaveMask<Lanes>(0), instruction_flags, r.v[3],
                             r.v[0], r.v[1], r.v[2]),
                        RJ_INTERNAL_ARITH_SUCCESS);
            },
            {0, 1, 2}, /*destination=*/3, /*destination_count=*/1);
      }
    }
  }
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing for the supplied entry point.
template <int Lanes, bool Bf8A, bool Bf8B, typename Call> void check_fp8_dot(Call call) {
  check_fp8_dot_simd<Lanes, Bf8A, Bf8B>(call);
  // One captured rounding/invalid-product witness per format pairing (#13691).
  constexpr uint32_t a =
      Bf8A ? (Bf8B ? 0x526563b0U : 0xd2e6da86U) : (Bf8B ? 0x003040feU : 0xd1539ce7U);
  constexpr uint32_t b =
      Bf8A ? (Bf8B ? 0x2bb0cb26U : 0xc5364dadU) : (Bf8B ? 0xfcbc8100U : 0x622dbba1U);
  constexpr uint32_t c = Bf8A ? (Bf8B ? 0xcc743234U : 0x2b21369bU) : (Bf8B ? 0U : 0xccb00900U);
  constexpr uint32_t expected =
      Bf8A ? (Bf8B ? 0xcc743e9bU : 0xc5184000U) : (Bf8B ? 0xffc00a3dU : 0xccb0092bU);
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
        continue;
      }
      Registers<4, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        r.v[0][lane] = a;
        r.v[1][lane] = b;
        r.v[2][lane] = c;
      }
      ASSERT_EQ(call(cpu | semantics, ~WaveMask<Lanes>(0), 0, r.v[2], r.v[0], r.v[1], r.v[2]),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        EXPECT_EQ(r.v[2][lane], expected);
      }
    }
  }
  if constexpr (Bf8A && Bf8B) {
    // BF8 1.0 * +inf with +inf C yields +inf unmodified and the factor NaN
    // (0xffc00a3d) when NEG_C flips C to -inf. special_word() sets FP32
    // fraction bits, so random lanes never produce an infinite C for resolve().
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics : semantics_modes()) {
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
          continue;
        }
        for (uint64_t modifier : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_DOT_NEG_C)}) {
          Registers<4, Lanes> r;
          for (int lane = 0; lane < Lanes; ++lane) {
            r.v[0][lane] = 0x0000003cU;
            r.v[1][lane] = 0x0000007cU;
            r.v[2][lane] = 0x7f800000U;
            r.v[3][lane] = 0xa5a5a5a5U;
          }
          SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << modifier);
          ASSERT_EQ(
              call(cpu | semantics, ~WaveMask<Lanes>(0), modifier, r.v[3], r.v[0], r.v[1], r.v[2]),
              RJ_INTERNAL_ARITH_SUCCESS);
          const uint32_t want = modifier ? 0xffc00a3dU : 0x7f800000U;
          for (int lane = 0; lane < Lanes; ++lane) {
            EXPECT_EQ(r.v[3][lane], want) << lane;
          }
        }
      }
    }
  }
  // Minimum subnormal times one is exactly representable in FP32. Check bits:
  // the broad DOT4 tolerance below can hide a decoder that flushes this term.
  // All lanes stay finite so this also exercises the ordinary SIMD path.
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      Registers<4, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        bool tiny_a = lane & 1;
        uint32_t sign = lane & 2 ? 0x80U : 0;
        r.v[0][lane] = (tiny_a ? 1U : (Bf8A ? 0x3cU : 0x38U)) | sign;
        r.v[1][lane] = tiny_a ? (Bf8B ? 0x3cU : 0x38U) : 1U;
        r.v[2][lane] = 0;
      }
      ASSERT_EQ(call(cpu | semantics, ~WaveMask<Lanes>(0), 0, r.v[3], r.v[0], r.v[1], r.v[2]),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        // E4M3FN: 2^-9; E5M2: 2^-16. Alternate the subnormal operand and sign.
        uint32_t expected = (lane & 1 ? Bf8A : Bf8B) ? 0x37800000U : 0x3b000000U;
        expected |= lane & 2 ? 0x80000000U : 0;
        EXPECT_EQ(r.v[3][lane], expected) << cpu << '/' << semantics << '/' << lane;
      }
    }
  }
  Registers<4, Lanes> input;
  std::minstd_rand random;
  for (int lane = 0; lane < Lanes; ++lane) {
    for (int reg = 0; reg < 2; ++reg) {
      bool bf8 = reg ? Bf8B : Bf8A;
      uint32_t word = 0;
      for (int byte = 0; byte < 4; ++byte) {
        // Magnitudes below four; all mantissa bits participate.
        uint32_t raw = uint32_t(random()) >> 23;
        int fraction = bf8 ? 2 : 3, bias = bf8 ? 15 : 7;
        uint8_t value = uint8_t((raw & 0x80) | ((bias - 2 + ((raw >> fraction) & 3)) << fraction) |
                                (raw & ((1U << fraction) - 1)));
        word |= uint32_t(value) << (8 * byte);
      }
      input.v[reg][lane] = word;
    }
    input.v[2][lane] = random_f32_bits(random);
    input.v[3][lane] = random_f32_bits(random);
  }
  input.v[0][2] = (input.v[0][2] & 0xffffff00U) | (Bf8A ? kBF8QuietNaNBits : kFP8QuietNaNBits);
  if constexpr (Bf8A) {
    input.v[0][3] = (input.v[0][3] & 0xffffff00U) | kBF8PositiveInfinityBits;
  }
  input.v[1][4] = (input.v[1][4] & 0xffffff00U) | (Bf8B ? kBF8QuietNaNBits : kFP8QuietNaNBits);
  input.v[1][5] =
      (input.v[1][5] & 0xffffff00U) | (Bf8B ? kBF8PositiveInfinityBits : kFP8QuietNaNBits);
  input.v[2][8] = kF32QuietNaNBits;
  input.v[2][9] = kF32PositiveInfinityBits;
  // Zero/subnormal and top-finite encodings across SIMD block boundaries.
  input.v[0][7] = 0x80010001U;
  input.v[1][7] = 0x01008001U;
  input.v[0][15] = Bf8A ? 0x7b7b7b7bU : 0x7e7e7e7eU;
  input.v[1][15] = 0x01010101U;
  input.v[2][7] = input.v[2][15] = 0;
  check_loose_dot<Lanes, false, false>(
      call, input,
      [](uint32_t actual, uint32_t a, uint32_t b, uint32_t c, uint32_t, uint64_t,
         uint32_t instruction_flags) {
        a = ((a >> (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_A_HIGH ? 16 : 0)) & 0xffffU) |
            ((a >> (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_A_LOW ? 0 : 16)) << 16);
        b = ((b >> (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_B_HIGH ? 16 : 0)) & 0xffffU) |
            ((b >> (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_B_LOW ? 0 : 16)) << 16);
        if (instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C) {
          c &= 0x7fffffffU;
        }
        if (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C) {
          c ^= 0x80000000U;
        }
        double sum = std::bit_cast<float>(c);
        for (int byte = 0; byte < 4; ++byte) {
          sum +=
              double(
                  std::bit_cast<float>(fp8_conversion_reference(Bf8A, uint8_t(a >> (8 * byte))))) *
              double(
                  std::bit_cast<float>(fp8_conversion_reference(Bf8B, uint8_t(b >> (8 * byte)))));
        }
        // Inherited bounded-factor DOT4 tolerance, also checked by this sample.
        expect_f32(actual, float(sum), RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, /*atol=*/4e-6,
                   /*rtol=*/2e-7);
      },
      RJ_INTERNAL_ARITH_DOT_ABS_C | RJ_INTERNAL_ARITH_DOT_NEG_C | RJ_INTERNAL_ARITH_DOT_LO_A_HIGH |
          RJ_INTERNAL_ARITH_DOT_LO_B_HIGH | RJ_INTERNAL_ARITH_DOT_HI_A_LOW |
          RJ_INTERNAL_ARITH_DOT_HI_B_LOW,
      true);
}

// Every modifier the DOT4 entry points accept.
constexpr uint32_t fp8_dot_modifiers =
    RJ_INTERNAL_ARITH_DOT_ABS_C | RJ_INTERNAL_ARITH_DOT_NEG_C | RJ_INTERNAL_ARITH_DOT_LO_A_HIGH |
    RJ_INTERNAL_ARITH_DOT_LO_B_HIGH | RJ_INTERNAL_ARITH_DOT_HI_A_LOW |
    RJ_INTERNAL_ARITH_DOT_HI_B_LOW;

// Differential coverage of the exact SIMD kernels against the unchanged
// inherited scalar model; the captured witnesses above remain the oracle.
// Exact DOT4 must agree bit for bit at every CPU level.
template <int Lanes, typename Call> void check_fp8_dot_exact_simd(Call call) {
  std::minstd_rand random;
  auto word = [&] { return uint32_t(random() >> 7) ^ (uint32_t(random() >> 7) << 16); };
  // Random bytes make NaN and infinity rare, so saturate selected operand
  // exponents to reach the invalid-product and infinity-priority rules.
  auto special_word = [&] { return word() | 0x7c7c7c7cU; };
  auto cpus = supported_cpu_levels();
  for (int scenario = 0; scenario < 192; ++scenario) {
    Registers<4, Lanes> input;
    for (int reg = 0; reg < 4; ++reg) {
      for (int lane = 0; lane < Lanes; ++lane) {
        input.v[reg][lane] = scenario % 3 == 0 && lane % 3 == reg % 3 ? special_word() : word();
      }
    }
    uint64_t instruction_flags = word() & fp8_dot_modifiers;
    if (scenario % 4 == 0) {
      instruction_flags |= dpp_modes[1];
    }
    auto exec_mask = exec_mask_for_case<Lanes>(scenario % 5);
    int aliasing_offset = scenario % 4;
    uint64_t flags = rocjitsu::arith::test::kStrictNan;
    auto reference = input;
    ASSERT_EQ((invoke_dot<false, false>(call, flags, exec_mask, instruction_flags,
                                        reference.v[aliasing_offset], reference.v[0],
                                        reference.v[1], reference.v[2], nullptr)),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint64_t cpu : cpus) {
      auto actual = input;
      SCOPED_TRACE(::testing::Message() << scenario << '/' << cpu);
      ASSERT_EQ((invoke_dot<false, false>(call, cpu | flags, exec_mask, instruction_flags,
                                          actual.v[aliasing_offset], actual.v[0], actual.v[1],
                                          actual.v[2], nullptr)),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        ASSERT_EQ(actual.v[aliasing_offset][lane], reference.v[aliasing_offset][lane]) << lane;
      }
      actual.expect_preserved(input, aliasing_offset, 1);
    }
  }
}

} // namespace

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Fp8Fp8W32, Arithmetic) {
  check_fp8_dot<32, false, false>(rj_internal_arith_v_dot4_f32_fp8_fp8_w32);
  check_fp8_dot_exact_simd<32>(rj_internal_arith_v_dot4_f32_fp8_fp8_w32);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Fp8Bf8W32, Arithmetic) {
  check_fp8_dot<32, false, true>(rj_internal_arith_v_dot4_f32_fp8_bf8_w32);
  check_fp8_dot_exact_simd<32>(rj_internal_arith_v_dot4_f32_fp8_bf8_w32);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Bf8Fp8W32, Arithmetic) {
  check_fp8_dot<32, true, false>(rj_internal_arith_v_dot4_f32_bf8_fp8_w32);
  check_fp8_dot_exact_simd<32>(rj_internal_arith_v_dot4_f32_bf8_fp8_w32);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Bf8Bf8W32, Arithmetic) {
  check_fp8_dot<32, true, true>(rj_internal_arith_v_dot4_f32_bf8_bf8_w32);
  check_fp8_dot_exact_simd<32>(rj_internal_arith_v_dot4_f32_bf8_bf8_w32);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Fp8Fp8W64, Arithmetic) {
  check_fp8_dot<64, false, false>(rj_internal_arith_v_dot4_f32_fp8_fp8_w64);
  check_fp8_dot_exact_simd<64>(rj_internal_arith_v_dot4_f32_fp8_fp8_w64);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Fp8Bf8W64, Arithmetic) {
  check_fp8_dot<64, false, true>(rj_internal_arith_v_dot4_f32_fp8_bf8_w64);
  check_fp8_dot_exact_simd<64>(rj_internal_arith_v_dot4_f32_fp8_bf8_w64);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Bf8Fp8W64, Arithmetic) {
  check_fp8_dot<64, true, false>(rj_internal_arith_v_dot4_f32_bf8_fp8_w64);
  check_fp8_dot_exact_simd<64>(rj_internal_arith_v_dot4_f32_bf8_fp8_w64);
}

// Check FP8/BF8 dot arithmetic, modifiers, and aliasing.
TEST(Dot4F32Bf8Bf8W64, Arithmetic) {
  check_fp8_dot<64, true, true>(rj_internal_arith_v_dot4_f32_bf8_bf8_w64);
  check_fp8_dot_exact_simd<64>(rj_internal_arith_v_dot4_f32_bf8_bf8_w64);
}
