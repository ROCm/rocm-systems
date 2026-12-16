// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Shared pre-GFX12 RDNA operand, modifier, alias and mask tests.
#include "common/contracts.h"
#include "common/cpu.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "compare/floating_point.h"
#include "compare/helpers.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace rocjitsu::arith::test {

// Exercise numeric routing and selected NaN causes without duplicating arithmetic.
template <int Bits, int Lanes, typename Call>
void check_pre_gfx12_compare(Call call, Call numeric) {
  using Mask = WaveMask<Lanes>;
  auto input = make_compare_float_inputs<Bits, Lanes>();
  for (int half = 0; half < (Bits == 16 ? 2 : 1); ++half) {
    write_compare_operand(input.v, Lanes - 1, Bits, 1, half);
    write_compare_operand(input.v + 2, Lanes - 1, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v, 0, Bits, compare_class_value<Bits>(half ? 1 : 0), half);
    write_compare_operand(input.v, 1, Bits, compare_class_value<Bits>(half ? 0 : 1), half);
    write_compare_operand(input.v + 2, 0, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v + 2, 1, Bits, compare_class_value<Bits>(8), half);
  }
  const uint64_t accepted =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_A |
      RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (Bits == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B : 0);
  expect_alu_invalid_flags<Bits != 64>(
      [&](uint64_t flags, uint64_t mode) {
        Mask result = ~Mask(0);
        uint32_t status = 0x100;
        int error = call(flags, 0, mode, &result, nullptr, nullptr, &status);
        EXPECT_EQ(result, ~Mask(0));
        EXPECT_EQ(status, 0x100U);
        return error;
      },
      accepted);
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (int scenario = 0; scenario < (Bits == 64 ? 6 : 8); ++scenario) {
        Mask exec_mask = scenario == 2 || scenario == 3 ? Mask(2)
                         : scenario == 4                ? Mask(1)
                         : scenario == 5                ? Mask(0)
                                                        : ~Mask(0);
        uint64_t mode = scenario == 3 || scenario == 5 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0;
        mode |= RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_B;
        if ((scenario == 1 || scenario == 7) && Bits == 16) {
          mode |= RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B;
        }
        if (scenario == 6) {
          mode |= dpp_modes[0];
        }
        if (scenario == 7) {
          mode |= dpp_modes[6];
        }
        const uint64_t flags =
            cpu | semantics | (scenario ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
            ((scenario & 1)
                 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE
                 : 0);
        const uint64_t numeric_flags =
            (flags & ~(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_SEMANTICS_MASK)) |
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
        Mask expected = ~Mask(0);
        ASSERT_EQ(numeric(numeric_flags, exec_mask, mode, &expected,
                          input.template operand < Bits == 64 ? 2 : 1 > (0),
                          input.template operand < Bits == 64 ? 2 : 1 > (2), nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        uint32_t expected_status = 0x100;
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
            (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
          comparison_mask<Lanes>(mode, exec_mask, [&](int source, int lane) {
            constexpr uint64_t mag = (1ULL << (Bits - 1)) - 1;
            const uint64_t x =
                compare_operand(input.v, source, Bits, mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) & mag;
            const uint64_t y =
                compare_operand(input.v + 2, lane, Bits, mode & RJ_INTERNAL_ARITH_ALU_HIGH_B) & mag;
            const uint64_t inf = compare_infinity<Bits>();
            auto invalid = [&](uint64_t v) {
              return v > inf &&
                     ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) || !(v & compare_quiet_bit<Bits>()));
            };
            if (invalid(x) || invalid(y)) {
              expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
            }
            if (!(flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && x < inf && y < inf &&
                ((x && !(x & inf)) || (y && !(y & inf)))) {
              expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
            }
            return false;
          });
        }
        for (int aliasing_register : {-1, 0, 2}) {
          expect_comparison(
              input, expected, RJ_INTERNAL_ARITH_SUCCESS, aliasing_register,
              [&](auto &registers, Mask *result) {
                uint32_t status = 0x100;
                int error = call(
                    flags, exec_mask, mode, result,
                    exec_mask ? registers.template operand < Bits == 64 ? 2 : 1 > (0) : nullptr,
                    exec_mask ? registers.template operand < Bits == 64 ? 2 : 1 > (2) : nullptr,
                    &status);
                EXPECT_EQ(status, expected_status);
                return error;
              });
        }
      }
    }
  }
}

} // namespace rocjitsu::arith::test
