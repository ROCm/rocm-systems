// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for packed FP16 selection operations.

#include "common/cpu.h"
#include "common/wave.h"
#include "fp/reference.h"
#include "fp/selection_test.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/rj_arith.h"

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <random>

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_min_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_min_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaxF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_max_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaxF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_max_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinNumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_min_num_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinNumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_min_num_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaxNumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_max_num_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaxNumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_max_num_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, false); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinimumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_minimum_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, true); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMinimumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_minimum_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, false, true); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaximumF16W32, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 32, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_maximum_f16_w32,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, true); });
}

// Check FP selection results with NaNs, modifiers, EXEC masks, and aliases.
TEST(FpPkMaximumF16W64, Arithmetic) {
  rocjitsu::arith::test::check_selection<16, 64, 2, /*Packed=*/true>(
      rj_internal_arith_v_pk_maximum_f16_w64,
      [](double x, double y) { return rocjitsu::arith::test::select_fp(x, y, true, true); });
}

// Selection preserves subnormal result bits even when arithmetic output flushing is enabled.
TEST(FpPackedSelection, PreservesDenormalResults) {
  const struct {
    decltype(&rj_internal_arith_v_pk_min_f16_w32) call;
    uint32_t b;
  } cases[] = {{rj_internal_arith_v_pk_min_f16_w32, 0x3c003c00U},
               {rj_internal_arith_v_pk_max_f16_w32, 0xbc00bc00U},
               {rj_internal_arith_v_pk_min_num_f16_w32, 0x3c003c00U},
               {rj_internal_arith_v_pk_max_num_f16_w32, 0xbc00bc00U},
               {rj_internal_arith_v_pk_minimum_f16_w32, 0x3c003c00U},
               {rj_internal_arith_v_pk_maximum_f16_w32, 0xbc00bc00U}};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      for (const auto &sample : cases) {
        rocjitsu::arith::test::Registers<3, 32> r;
        for (int lane = 0; lane < 32; ++lane) {
          r.v[0][lane] = 0x80010001U;
          r.v[1][lane] = sample.b;
        }
        ASSERT_EQ(sample.call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                              0xffffffffU, 0, r.v[2], r.v[0], r.v[1], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(r.v[2][lane], 0x80010001U);
        }
      }
    }
  }
}

// gfx1201 observations support first-NaN selection and preserved positive subnormals under output
// flushing.
TEST(FpPackedSelection, FirstNaN) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (auto call :
           {rj_internal_arith_v_pk_minimum_f16_w32, rj_internal_arith_v_pk_maximum_f16_w32}) {
        Registers<3, 32> r;
        r.v[0][0] = 0x7c04fe01U;
        r.v[1][0] = 0xfe017c04U;
        ASSERT_EQ(
            call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 1, 0, r.v[2], r.v[0], r.v[1], nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[2][0], 0x7e04fe01U);
      }
    }
  }
}

namespace {
// Reference selection uses numeric comparisons; inputs and expected special
// encodings follow the inherited packed_select3_f16 contract (or MI350X first-NaN /
// denormal-preserving propagation when gfx950 is true).
uint16_t packed_pick(uint16_t a, uint16_t b, bool maximum, bool propagate, bool gfx950 = false) {
  const bool an = (a & 0x7fffU) > 0x7c00U, bn = (b & 0x7fffU) > 0x7c00U;
  if (an || bn) {
    if (propagate) {
      return gfx950 ? uint16_t((an ? a : b) | 0x200U) : 0x7e00U;
    }
    return an ? (bn ? uint16_t(a | 0x200U) : b) : a;
  }
  double x = rocjitsu::arith::test::fp_value(a, 16);
  double y = rocjitsu::arith::test::fp_value(b, 16);
  if (x == y) {
    return maximum ? a & b : a | b;
  }
  return (maximum ? x > y : x < y) ? a : b;
}

// Vary packed selectors/signs, guest flushing, CLAMP, aliases, and both EXEC widths.
template <int Lanes, bool Gfx950 = false, class Call>
void check_packed_ternary(Call call, bool maximum, bool propagate) {
  using namespace rocjitsu::arith::test;
  for (uint64_t semantics : semantics_modes()) {
    uint32_t status = 0x80000000U;
    const int expected =
        !Gfx950 && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
            ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
            : RJ_INTERNAL_ARITH_SUCCESS;
    EXPECT_EQ(call(semantics, 0, 0, nullptr, nullptr, nullptr, nullptr, &status), expected);
    EXPECT_EQ(status, 0x80000000U);
  }
  Registers<4, Lanes> input;
  std::minstd_rand random;
  for (int reg = 0; reg < 3; ++reg) {
    for (int lane = 0; lane < Lanes; ++lane) {
      const uint32_t low = uint32_t(random() >> 15);
      input.v[reg][lane] = low | (uint32_t(random() >> 15) << 16);
    }
  }
  // Distinct signaling/quiet payloads, signed zeros, and selected denormals.
  for (int reg = 0; reg < 3; ++reg) {
    input.v[reg][0] = 0xfc010001U + reg;
    input.v[reg][1] = 0x7e230000U | (reg == 1 ? 0x8000U : 0U);
  }
  const uint64_t modes_to_test[] = {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                    RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                    RJ_INTERNAL_ARITH_SEMANTICS_LOOSE};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : modes_to_test) {
      if (!Gfx950 && propagate && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
        using Mask = WaveMask<Lanes>;
        constexpr Mask active = Mask(1) << (Lanes - 1);
        Registers<4, Lanes> r;
        r.v[0][0] = 0x7e007e00; // Inactive.
        r.v[0][Lanes - 1] = 0xfc013c00;
        r.v[1][Lanes - 1] = r.v[2][Lanes - 1] = 0x40004000;
        const uint64_t flags = cpu | semantics;
        ASSERT_EQ(call(flags, active, RJ_INTERNAL_ARITH_PK_HI_A_LOW, r.v[3], r.v[0], r.v[1], r.v[2],
                       nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint32_t saved = r.v[3][Lanes - 1];
        EXPECT_EQ(call(flags, active, 0, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(r.v[3][Lanes - 1], saved);
        continue;
      }
      for (uint64_t state :
           {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
        for (uint32_t mode : {0U, RJ_INTERNAL_ARITH_PK_CLAMP,
                              RJ_INTERNAL_ARITH_PK_LO_A_HIGH | RJ_INTERNAL_ARITH_PK_HI_C_LOW |
                                  RJ_INTERNAL_ARITH_PK_NEG_LO_B | RJ_INTERNAL_ARITH_PK_NEG_HI_A}) {
          for (int alias : {3, 0, 1, 2}) {
            Registers<4, Lanes> r = input;
            using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
            constexpr Mask exec_mask = Mask(0x5a5a5a5aa5a5a5a5ULL);
            ASSERT_EQ(call(cpu | state | semantics, exec_mask, mode, r.v[alias], r.v[0], r.v[1],
                           r.v[2], nullptr),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < Lanes; ++lane) {
              uint32_t expected = 0;
              for (int half = 0; half < 2; ++half) {
                uint16_t operands[3];
                for (int reg = 0; reg < 3; ++reg) {
                  bool high = half ? !(mode & (1U << (10 + reg))) : mode & (1U << (7 + reg));
                  uint16_t value = input.v[reg][lane] >> (high ? 16 : 0);
                  if (mode & (1U << (3 * half + reg))) {
                    value ^= 0x8000U;
                  }
                  if ((state & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && !(value & 0x7c00U)) {
                    value &= 0x8000U;
                  }
                  operands[reg] = value;
                }
                uint16_t value =
                    packed_pick(packed_pick(operands[0], operands[1], maximum, propagate, Gfx950),
                                operands[2], maximum, propagate, Gfx950);
                bool nan = (value & 0x7fffU) > 0x7c00U;
                if ((mode & RJ_INTERNAL_ARITH_PK_CLAMP) &&
                    !(nan && (state & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF))) {
                  value = nan || (value & 0x8000U) ? 0 : value > 0x3c00U ? 0x3c00U : value;
                }
                expected |= uint32_t(value) << (16 * half);
              }
              EXPECT_EQ(r.v[alias][lane],
                        (exec_mask >> lane) & 1 ? expected : input.v[alias][lane]);
            }
            r.expect_preserved(input, alias, 1);
          }
        }
      }
    }
  }
}
} // namespace

// Strict gfx1250 qualification depends only on the selected halves of active lanes.
template <int Lanes, typename Call> void check_strict_nan_gate(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  constexpr Mask exec = Mask(1) << (Lanes - 1);
  for (auto cpu : supported_cpu_levels()) {
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    uint32_t status = 0x80;
    ASSERT_EQ(call(flags, 0, RJ_INTERNAL_ARITH_PK_HI_A_LOW, nullptr, nullptr, nullptr, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint32_t mode : {0u, RJ_INTERNAL_ARITH_PK_HI_A_LOW}) {
      Registers<3, Lanes> r{};
      r.v[0][0] = 0x7e007e00; // Inactive.
      r.v[0][Lanes - 1] = mode ? 0x7e003c00 : 0x3c003c00;
      ASSERT_EQ(call(flags, exec, mode, r.v[2], r.v[0], r.v[1], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      r.v[2][Lanes - 1] = 0xdeadbeef;
      r.v[0][Lanes - 1] = 0x3c007e00;
      EXPECT_EQ(call(flags, exec, mode, r.v[2], r.v[0], r.v[1], &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(r.v[2][Lanes - 1], 0xdeadbeefu);
    }
    EXPECT_EQ(status, 0x80u);
  }
}
TEST(FpPackedSelection, StrictGfx1250NaNs) {
  check_strict_nan_gate<32>(rj_internal_arith_v_pk_minimum_f16_w32_gfx1250);
  check_strict_nan_gate<32>(rj_internal_arith_v_pk_maximum_f16_w32_gfx1250);
  check_strict_nan_gate<64>(rj_internal_arith_v_pk_minimum_f16_w64_gfx1250);
  check_strict_nan_gate<64>(rj_internal_arith_v_pk_maximum_f16_w64_gfx1250);
}

TEST(FpPkTernarySelection, Wave32) {
  check_packed_ternary<32>(rj_internal_arith_v_pk_minimum3_f16_w32, false, true);
  check_packed_ternary<32>(rj_internal_arith_v_pk_maximum3_f16_w32, true, true);
  check_packed_ternary<32>(rj_internal_arith_v_pk_min3_num_f16_w32, false, false);
  check_packed_ternary<32>(rj_internal_arith_v_pk_max3_num_f16_w32, true, false);
}
TEST(FpPkTernarySelection, Wave64) {
  check_packed_ternary<64>(rj_internal_arith_v_pk_minimum3_f16_w64, false, true);
  check_packed_ternary<64>(rj_internal_arith_v_pk_maximum3_f16_w64, true, true);
  check_packed_ternary<64>(rj_internal_arith_v_pk_min3_num_f16_w64, false, false);
  check_packed_ternary<64>(rj_internal_arith_v_pk_max3_num_f16_w64, true, false);
}
TEST(FpPkTernarySelection, Wave32Gfx950) {
  check_packed_ternary<32, true>(rj_internal_arith_v_pk_minimum3_f16_w32_gfx950, false, true);
  check_packed_ternary<32, true>(rj_internal_arith_v_pk_maximum3_f16_w32_gfx950, true, true);
}
TEST(FpPkTernarySelection, Wave64Gfx950) {
  check_packed_ternary<64, true>(rj_internal_arith_v_pk_minimum3_f16_w64_gfx950, false, true);
  check_packed_ternary<64, true>(rj_internal_arith_v_pk_maximum3_f16_w64_gfx950, true, true);
}

TEST(FpPkTernarySelection, Gfx950TrapstsCauses) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    for (bool maximum : {false, true}) {
      auto fn32 = maximum ? rj_internal_arith_v_pk_maximum3_f16_w32_gfx950
                          : rj_internal_arith_v_pk_minimum3_f16_w32_gfx950;
      auto fn64 = maximum ? rj_internal_arith_v_pk_maximum3_f16_w64_gfx950
                          : rj_internal_arith_v_pk_minimum3_f16_w64_gfx950;
      Registers<4, 64> r;
      // MI350X capture: low half (0x0001, 0x0000, 0x7c00) raises stage-1 INPUT_DENORM (0x02)
      // despite infinite C; high half (0x7e01, 0x7c00, 0xfc00) has qNaN and raises nothing.
      r.v[0][0] = 0x7e010001U;
      r.v[1][0] = 0x7c000000U;
      r.v[2][0] = 0xfc007c00U;
      uint32_t status = 0x40U;
      ASSERT_EQ(fn32(flags, 1U, 0, r.v[3], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x42U);

      // Aliased destination d == a with sNaN in high half and subnormal in low half.
      r.v[0][63] = 0x7c050001U;
      r.v[1][63] = 0x3c003c00U;
      r.v[2][63] = 0x40004000U;
      status = 0x40U;
      ASSERT_EQ(fn64(flags, 1ULL << 63, 0, r.v[0], r.v[0], r.v[1], r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x43U);

      // DX10_CLAMP and PK_CLAMP both suppress TRAPSTS, while active EXEC requires non-null status.
      r.v[0][0] = 0x7c050001U;
      r.v[1][0] = 0x3c003c00U;
      r.v[2][0] = 0x40004000U;
      status = 0x40U;
      ASSERT_EQ(fn32(flags & ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1U, 0, r.v[3], r.v[0], r.v[1],
                     r.v[2], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x40U);
      ASSERT_EQ(
          fn32(flags, 1U, RJ_INTERNAL_ARITH_PK_CLAMP, r.v[3], r.v[0], r.v[1], r.v[2], &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x40U);
      EXPECT_EQ(fn32(flags, 1U, 0, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    }
  }
}

// Preserve the inherited NaN-selection captures while exercising the public APIs.
TEST(FpPackedHalf, CapturedNanSelection) {
  struct Case {
    uint16_t a, b;
    std::array<uint16_t, 3> arithmetic, select;
  };
  constexpr Case cases[] = {
      {0x7fc1, 0xff80, {0x7fc1, 0x7fc1, 0x7fc1}, {0x7fc1, 0x7fc1, 0x7fc1}},
      {0xff80, 0x7fc1, {0xff80, 0xff80, 0xff80}, {0xff80, 0xff80, 0xff80}},
      {0x7c01, 0xff80, {0x7c01, 0x7e01, 0x7e01}, {0x7c01, 0x7e01, 0x7e01}},
      {0x7fc1, 0xfc02, {0x7fc1, 0x7fc1, 0x7fc1}, {0x7fc1, 0xfe02, 0x7fc1}},
      {0x3c00, 0x7c01, {0x7c01, 0x7e01, 0x7e01}, {0x3c00, 0x7e01, 0x3c00}},
  };
  using Call = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *, const uint32_t *,
                       uint32_t *);
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool gfx12 : {false, true}) {
      const std::array<Call, 4> calls = {
          gfx12 ? rj_internal_arith_v_pk_add_f16_w32_gfx12 : rj_internal_arith_v_pk_add_f16_w32,
          gfx12 ? rj_internal_arith_v_pk_mul_f16_w32_gfx12 : rj_internal_arith_v_pk_mul_f16_w32,
          gfx12 ? rj_internal_arith_v_pk_min_num_f16_w32 : rj_internal_arith_v_pk_min_f16_w32,
          gfx12 ? rj_internal_arith_v_pk_max_num_f16_w32 : rj_internal_arith_v_pk_max_f16_w32};
      for (bool ieee : {false, true}) {
        const int profile = gfx12 ? 2 : int(ieee);
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
        for (int operation = 0; operation < 4; ++operation) {
          for (const auto &sample : cases) {
            const uint16_t expected = (operation < 2 ? sample.arithmetic : sample.select)[profile];
            uint32_t a[32]{}, b[32]{}, output[32]{};
            a[0] = uint32_t(sample.a) * 0x10001U;
            b[0] = uint32_t(sample.b) * 0x10001U;
            const uint32_t *lhs = a, *rhs = b;
            uint32_t *destination = output, status = 0;
            for (bool clamp : {false, true}) {
              ASSERT_EQ(calls[operation](flags, 1U, clamp ? RJ_INTERNAL_ARITH_PK_CLAMP : 0,
                                         destination, lhs, rhs, &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              const uint16_t result = clamp ? (expected > 0x7c00U ? 0 : 0x3c00U) : expected;
              EXPECT_EQ(output[0], uint32_t(result) * 0x10001U)
                  << "cpu=" << cpu << " profile=" << profile << " op=" << operation
                  << " clamp=" << clamp << " a=" << sample.a << " b=" << sample.b;
            }
          }
        }
      }
    }
  }
}

namespace {

template <typename Mask, typename Call>
void check_rdna_packed_causes(Call call, bool legacy, bool nan_propagating) {
  constexpr unsigned lanes = sizeof(Mask) * 8;
  const Mask last = Mask{1} << (lanes - 1);
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    uint32_t a[lanes]{}, b[lanes]{}, output[lanes]{};
    a[lanes - 1] = 0x7c350001;
    b[lanes - 1] = 0x40003c00;
    a[0] = 0x7c357c35;
    const uint32_t *pa = a, *pb = b;
    uint32_t *pd = output;
    const uint64_t flags = cpu | policy | (legacy ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
    uint32_t status = 0x40;
    // Only the last lane participates. Its high half has a signaling NaN
    // and its low half a finite pair containing a preserved subnormal.
    ASSERT_EQ(call(flags, last, 0, pd, pa, pb, &status), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x43u);
    EXPECT_EQ(output[0], 0u);
    // Route solely B's high normal and A's low subnormal to both results.
    const uint32_t choose_low_a_high_b =
        RJ_INTERNAL_ARITH_PK_HI_A_LOW | RJ_INTERNAL_ARITH_PK_LO_B_HIGH;
    status = 0x40;
    pd = a;
    ASSERT_EQ(call(flags, last, choose_low_a_high_b, pd, pa, pb, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x42u);
    EXPECT_EQ(a[0], 0x7c357c35u);
    EXPECT_EQ(uint16_t(a[lanes - 1]), uint16_t(a[lanes - 1] >> 16));
    a[lanes - 1] = 0x7c350001;
    status = 0x40;
    ASSERT_EQ(call(flags, last, RJ_INTERNAL_ARITH_PK_CLAMP, pd, pa, pb, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x40u);
    a[lanes - 1] = 0x7c350001;
    if (legacy) {
      ASSERT_EQ(call(flags & ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, last, 0, pd, pa, pb, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x40u);
    }
    ASSERT_EQ(call(flags, Mask{}, 0, nullptr, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    const bool explicit_reporting =
        policy == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    EXPECT_EQ(call(flags, last, RJ_INTERNAL_ARITH_PK_CLAMP, pd, pa, pb, nullptr),
              explicit_reporting ? RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS
                                 : RJ_INTERNAL_ARITH_SUCCESS);
    a[lanes - 1] = 0x7c350001;
    EXPECT_EQ(call(flags, last, RJ_INTERNAL_ARITH_DPP8, pd, pa, pb, &status),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(a[lanes - 1], 0x7c350001u);
    EXPECT_EQ(status, 0x40u);
    // NaN priority differs between gfx12 numeric/propagating selections.
    if (!legacy) {
      ASSERT_EQ(call(flags, last, 0, pd, pa, pb, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(uint16_t(a[lanes - 1] >> 16), nan_propagating ? 0x7e35u : 0x4000u);
    }
  }
}
} // namespace

TEST(FpPackedSelection, RdnaSelectedHalvesShareCauseReduction) {
  for (auto f :
       {rj_internal_arith_v_pk_min_f16_w32_gfx10, rj_internal_arith_v_pk_max_f16_w32_gfx10}) {
    check_rdna_packed_causes<uint32_t>(f, true, false);
  }
  for (auto f :
       {rj_internal_arith_v_pk_min_f16_w64_gfx10, rj_internal_arith_v_pk_max_f16_w64_gfx10}) {
    check_rdna_packed_causes<uint64_t>(f, true, false);
  }
  for (auto f : {rj_internal_arith_v_pk_min_num_f16_w32_gfx12,
                 rj_internal_arith_v_pk_max_num_f16_w32_gfx12}) {
    check_rdna_packed_causes<uint32_t>(f, false, false);
  }
  for (auto f : {rj_internal_arith_v_pk_min_num_f16_w64_gfx12,
                 rj_internal_arith_v_pk_max_num_f16_w64_gfx12}) {
    check_rdna_packed_causes<uint64_t>(f, false, false);
  }
  for (auto f : {rj_internal_arith_v_pk_minimum_f16_w32_gfx12,
                 rj_internal_arith_v_pk_maximum_f16_w32_gfx12}) {
    check_rdna_packed_causes<uint32_t>(f, false, true);
  }
  for (auto f : {rj_internal_arith_v_pk_minimum_f16_w64_gfx12,
                 rj_internal_arith_v_pk_maximum_f16_w64_gfx12}) {
    check_rdna_packed_causes<uint64_t>(f, false, true);
  }
}
