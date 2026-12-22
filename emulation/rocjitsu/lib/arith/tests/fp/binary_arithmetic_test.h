// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared FP add/subtract/multiply test scenarios and result checks.
// Shared family test runner; instruction-specific cases supply operations and expectations.

#pragma once

#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "fp/elementwise.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>
#include <vector>

namespace rocjitsu::arith::test {
// Check explicit expectations for all guest rounding modes on the last lane,
// including the upper Wave64 half. Expectations do not use host FP arithmetic.
// RDNA4 entry points are also checked in strict exact mode.
template <int Lanes, typename Call>
void check_binary64_rounding(Call call, uint64_t a, uint64_t b, const uint64_t (&expected)[4],
                             uint64_t instruction_flags = 0, uint64_t fp_flags = 0,
                             bool gfx12 = true) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      if (!gfx12) {
        continue;
      }
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << rounding);
        Registers<6, Lanes> r;
        write_fp(r.v, Lanes - 1, 64, a);
        write_fp(r.v + 2, Lanes - 1, 64, b);
        ASSERT_EQ(call(cpu | semantics | fp_flags | (uint64_t(rounding) << 24),
                       Mask(1) << (Lanes - 1), instruction_flags, r.v + 4, r.v, r.v + 2, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 4, Lanes - 1, 64), expected[rounding]);
      }
    }
  }
}

// Controls that differ between instruction families without changing the numeric runner.
struct BinaryArithmeticOptions {
  bool half_selectors = true;
  bool half_exact = true;
  bool full_status_domain = false;
};

// Test ADD/SUB/SUBREV/MUL, using the independent scalar reference at the call site. FP32, packed
// FP16 and FP64 have exact numeric support on these inputs; scalar FP16 supports Loose but rejects
// bit_exact_strict and bit_exact_strict_with_fp_status. Reporting is supported only by FP32 MUL,
// whose named tests also exercise its literal exception cases separately.
// A shared signature avoids specializing the driver for each scalar expression.
template <int Width, int Lanes, bool Packed = false, typename Call>
void check_binary_arithmetic(Call call, double (*reference)(double, double), bool gfx12,
                             bool fp_status_supported = false,
                             BinaryArithmeticOptions options = {}) {
  static_assert(Width == 16 || Width == 32 || Width == 64);
  static_assert(Lanes == 32 || Lanes == 64);
  static_assert(!Packed || Width == 16);
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  using Bank = Registers<10, Lanes>;
  Bank input = make_fp_inputs<Width, Lanes>();

  expect_invalid_fp_requests([&](uint64_t flags, uint64_t instruction_flags) {
    Bank result = input;
    uint32_t fp_status = 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;
    int error = call(flags, ~Mask(0), instruction_flags,
                     result.template operand < Width == 64 ? 2 : 1 > (6),
                     result.template operand < Width == 64 ? 2 : 1 > (0),
                     result.template operand < Width == 64 ? 2 : 1 > (2), &fp_status);
    result.expect_preserved(input, 0, 0);
    EXPECT_EQ(fp_status, 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0);
    EXPECT_EQ(call(flags, ~Mask(0), instruction_flags, nullptr, nullptr, nullptr, &fp_status),
              error);
    return error;
  });

  std::vector<uint64_t> instruction_flag_cases = {0, RJ_INTERNAL_ARITH_ALU_NEG_A,
                                                  Packed ? RJ_INTERNAL_ARITH_PK_CLAMP
                                                         : RJ_INTERNAL_ARITH_ALU_CLAMP};
  if constexpr (Width == 16 && !Packed) {
    if (options.half_selectors) {
      instruction_flag_cases.push_back(RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D);
    } else {
      for (uint64_t high : {RJ_INTERNAL_ARITH_ALU_HIGH_A, RJ_INTERNAL_ARITH_ALU_HIGH_B,
                            RJ_INTERNAL_ARITH_ALU_HIGH_D}) {
        EXPECT_EQ(call(RJ_INTERNAL_CPU_BASELINE | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                       ~Mask(0), high, nullptr, nullptr, nullptr, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      }
    }
  }
  if constexpr (Width != 64 && !Packed) {
    instruction_flag_cases.push_back(RJ_INTERNAL_ARITH_DPP8 |
                                     (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT));
    instruction_flag_cases.push_back(RJ_INTERNAL_ARITH_DPP8 |
                                     (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT) |
                                     RJ_INTERNAL_ARITH_DPP_FI | RJ_INTERNAL_ARITH_ALU_NEG_A);
  }
  if constexpr (Width == 32) {
    instruction_flag_cases.push_back(RJ_INTERNAL_ARITH_ALU_OMOD_2);
    instruction_flag_cases.push_back(RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_A);
  }
  std::vector<int> aliasing_offsets = {6, 0, 2};
  if constexpr (Width == 64) {
    aliasing_offsets.push_back(1);
  }

  const auto cpu_levels = rocjitsu::arith::test::supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (uint64_t instruction_flags : instruction_flag_cases) {
        for (Mask exec_mask :
             {Mask(0), ~Mask(0), Mask(0xaaaaaaaaaaaaaaaaULL), Mask(1) << (Lanes - 1)}) {
          for (int aliasing_offset : aliasing_offsets) {
            SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << instruction_flags
                                              << '/' << exec_mask << '/' << aliasing_offset);
            Bank result = input, expected = input;
            uint32_t fp_status = 0x80000000U;
            int error = call(cpu | semantics, exec_mask, instruction_flags,
                             result.template operand < Width == 64 ? 2 : 1 > (aliasing_offset),
                             result.template operand < Width == 64 ? 2 : 1 > (0),
                             result.template operand < Width == 64 ? 2 : 1 > (2), &fp_status);
            if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                (!fp_status_supported ||
                 (Width != 64 && !options.full_status_domain &&
                  (instruction_flags &
                   (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK))))) {
              EXPECT_EQ(error, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
              result.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            if (Width == 16 && !Packed && !options.half_exact &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
              EXPECT_EQ(error, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
              result.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
            bool reporting =
                (fp_status_supported &&
                 semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS);
            if (!reporting || !exec_mask) {
              EXPECT_EQ(fp_status, 0x80000000U);
            } else {
              EXPECT_EQ(fp_status & 0x80000000U, 0x80000000U);
            }
            for (int lane = 0; lane < Lanes; ++lane) {
              if (!((exec_mask >> lane) & 1)) {
                continue;
              }
              for (int half = 0; half < (Packed ? 2 : 1); ++half) {
                int a_half =
                    Packed ? half
                           : Width == 16 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_A);
                int b_half =
                    Packed ? half
                           : Width == 16 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_B);
                int d_half =
                    Packed ? half
                           : Width == 16 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D);
                // DPP8 reverses groups of eight; inactive sources become zero unless FI is set.
                int source_lane = !Packed && (instruction_flags & RJ_INTERNAL_ARITH_DPP8)
                                      ? (lane & ~7) + 7 - (lane & 7)
                                      : lane;
                uint64_t a = read_fp(input.v, source_lane, Width, a_half);
                if (!Packed && (instruction_flags & RJ_INTERNAL_ARITH_DPP8) &&
                    !(instruction_flags & RJ_INTERNAL_ARITH_DPP_FI) &&
                    !((exec_mask >> source_lane) & 1)) {
                  a = 0;
                }
                uint64_t b = read_fp(input.v + 2, lane, Width, b_half);
                uint64_t source_instruction_flags =
                    Packed ? (instruction_flags >> (half ? 3 : 0)) & 7 : instruction_flags;
                double x = modified_fp(fp_value(a, Width), source_instruction_flags, 0);
                double y = modified_fp(fp_value(b, Width), source_instruction_flags, 1);
                double value = reference(x, y);
                // gfx11 ignores OMOD under the default guest FP mode.
                if (Width == 32 && gfx12 && (instruction_flags & RJ_INTERNAL_ARITH_ALU_OMOD_2)) {
                  value = double(float(value)) * 2;
                }
                if (instruction_flags &
                    (Packed ? RJ_INTERNAL_ARITH_PK_CLAMP : RJ_INTERNAL_ARITH_ALU_CLAMP)) {
                  value = !(value > 0) ? 0 : std::min(value, 1.0);
                }
                write_fp(expected.v + aliasing_offset, lane, Width, fp_bits(value, Width), d_half);
              }
            }
            expect_fp_result<Width, Packed>(
                input, result, expected, exec_mask, aliasing_offset, instruction_flags,
                Width == 32 ? semantics : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                /*atol=*/Width == 64 ? 1e-14 : 1e-5,
                /*rtol=*/Width == 16 ? 5e-4
                : Width == 32        ? 1e-6
                                     : 1e-14);
          }
        }
      }
    }
  }
}
} // namespace rocjitsu::arith::test
