// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Fused arithmetic across FP widths, aliases, and guest controls.
// Shared family test runner; instruction-specific cases supply operations and expectations.

#pragma once

#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "fp/elementwise.h"
#include "fp/fma_reference.h"
#include "fp/fma_simd_test.h"
#include "fp/omod_f64_test.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <array>
#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith::test {

// Exercise FP32/FP64 FMA arithmetic, modifiers, EXEC, aliasing and API errors.
// FP32's inherited model matches IEEE FMA for these normal fractional inputs
// with default guest rounding; special values are checked by classification.
// FP64's computed reference is used only for loose numeric comparisons.
// exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Width, int Lanes, bool Accumulate = false, typename Call>
void check_fma(Call entry_point, bool gfx12, bool exact = true, bool rdna3_status = false) {
  static_assert(Width == 32 || Width == 64);
  static_assert(Lanes == 32 || Lanes == 64);
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  static_assert(!Accumulate || Width == 32);
  // FMAC reads its addend from D and has no explicit C operand.
  using Destination = std::conditional_t<Width == 64, uint32_t *const *, uint32_t *>;
  using Source = std::conditional_t<Width == 64, const uint32_t *const *, const uint32_t *>;
  auto call = [&](uint64_t flags, Mask exec_mask, uint64_t instruction_flags, Destination d,
                  Source a, Source b, Source c, uint32_t *fp_status) {
    if constexpr (Accumulate) {
      return entry_point(flags, exec_mask, instruction_flags, d, a, b, fp_status);
    } else {
      return entry_point(flags, exec_mask, instruction_flags, d, a, b, c, fp_status);
    }
  };
  if constexpr (Width == 32) {
    check_fma_simd<Width, Lanes>(
        call,
        {0, RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_B, RJ_INTERNAL_ARITH_ALU_CLAMP,
         RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4,
         RJ_INTERNAL_ARITH_ALU_OMOD_HALF, RJ_INTERNAL_ARITH_DPP8,
         RJ_INTERNAL_ARITH_DPP16 | (0x1bULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
             RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK,
         RJ_INTERNAL_ARITH_DPP16 | (0x101ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
             RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK});
  }
  using Registers = rocjitsu::arith::test::Registers<10, Lanes>;
  Registers input = make_fp_inputs<Width, Lanes>();

  auto invalid_request = [&](uint64_t flags, uint64_t instruction_flags) {
    Registers r = input;
    int aliasing_offset = 6;
    Mask exec_mask = ~Mask(0);
    uint32_t fp_status = 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;

    int result =
        call(flags, exec_mask, instruction_flags, r.template operand<Width / 32>(aliasing_offset),
             r.template operand<Width / 32>(0), r.template operand<Width / 32>(2),
             r.template operand<Width / 32>(4), &fp_status);
    r.expect_preserved(input, 0, 0);
    EXPECT_EQ(fp_status, 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0);
    EXPECT_EQ(
        call(flags, exec_mask, instruction_flags, nullptr, nullptr, nullptr, nullptr, &fp_status),
        result);
    return result;
  };
  expect_invalid_fma_requests(invalid_request);

  // FP32 exercises DPP8, OMOD and combined ABS/NEG in addition to the
  // basic modifiers common to both formats. gfx11 ignores OMOD under the
  // default guest FP mode; compute_fma_expected accounts for that difference.
  const uint64_t instruction_flag_cases[] = {
      0,
      RJ_INTERNAL_ARITH_ALU_NEG_A,
      RJ_INTERNAL_ARITH_ALU_CLAMP,
      RJ_INTERNAL_ARITH_DPP8 | (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT),
      RJ_INTERNAL_ARITH_DPP8 | (0x53977ULL << RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT) |
          RJ_INTERNAL_ARITH_DPP_FI | RJ_INTERNAL_ARITH_ALU_NEG_A,
      RJ_INTERNAL_ARITH_ALU_OMOD_2,
      RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_A,
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A};
  const int mode_count = Width == 32 ? 7 : 3;
  // The last offset tests partial overlap of the two-VGPR FP64 operands.
  const int aliasing_offsets[] = {6, 0, 2, 4, 1};
  const int aliasing_count = Accumulate ? 3 : Width == 64 ? 5 : 4;

  if constexpr (Width == 64) {
    Registers r;
    write_fp(r.v, 0, 64, 0x3ff8000000000000ULL); // 1.5 * 1 + 0.
    write_fp(r.v + 2, 0, 64, 0x3ff0000000000000ULL);
    write_fp(r.v + 4, 0, 64, 0);
    check_fp64_omod<Lanes>(
        [&](uint64_t flags, uint64_t modifier, uint32_t *const *d) {
          return call(flags, Mask(1), modifier, d, r.template operand<Width / 32>(0),
                      r.template operand<Width / 32>(2), r.template operand<Width / 32>(4),
                      nullptr);
        },
        1.5, gfx12);
  }
  const auto cpu_levels = rocjitsu::arith::test::supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    if constexpr (Width == 64) {
      if (gfx12) {
        // OMOD flushes an already-tiny result to +0, but preserves the sign
        // when scaling a normal result into the subnormal range.
        for (auto sample :
             {std::array<uint64_t, 3>{0x000fffffffffffffULL, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
              std::array<uint64_t, 3>{0x8010000000000000ULL, RJ_INTERNAL_ARITH_ALU_OMOD_HALF,
                                      0x8000000000000000ULL}}) {
          Registers r;
          write_fp(r.v, 0, 64, sample[0]);
          write_fp(r.v + 2, 0, 64, 0x3ff0000000000000ULL);
          write_fp(r.v + 4, 0, 64, 0);
          ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, Mask(1), sample[1],
                         r.template operand<Width / 32>(6), r.template operand<Width / 32>(0),
                         r.template operand<Width / 32>(2), r.template operand<Width / 32>(4),
                         nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(read_fp(r.v + 6, 0, 64), sample[2]);
        }
      }
    }
    if constexpr (Width == 32 && !Accumulate) {
      // Independent OMOD witnesses cover x4 and signed tiny results under x0.5.
      for (auto sample :
           {std::array<uint32_t, 3>{0x00ffffffU, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0U},
            std::array<uint32_t, 3>{0x80ffffffU, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x80000000U},
            std::array<uint32_t, 3>{0x3fc00000U, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x40c00000U}}) {
        for (uint64_t semantics :
             {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
          Registers r{};
          r.v[0][0] = sample[0];
          r.v[2][0] = 0x3f800000U;
          r.v[4][0] = 0;
          uint64_t flags =
              cpu | semantics | (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
          ASSERT_EQ(call(flags, Mask(1), sample[1], r.template operand<Width / 32>(6),
                         r.template operand<Width / 32>(0), r.template operand<Width / 32>(2),
                         r.template operand<Width / 32>(4), nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[6][0], sample[2]);
        }
      }
    }
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (int mode_index = 0; mode_index < mode_count; ++mode_index) {
        uint64_t instruction_flags = instruction_flag_cases[mode_index];
        for (Mask exec_mask :
             {Mask(0), ~Mask(0), Mask(0xaaaaaaaaaaaaaaaaULL), Mask(1) << (Lanes - 1)}) {
          for (int aliasing_index = 0; aliasing_index < aliasing_count; ++aliasing_index) {
            int aliasing_offset = aliasing_offsets[aliasing_index];
            SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << instruction_flags
                                              << '/' << exec_mask << '/' << aliasing_offset);
            Registers r = input, expected_registers = input;
            uint64_t flags = cpu | semantics;
            uint32_t fp_status = 0x80000000U;

            const bool reports_status = Width == 32 && (gfx12 || rdna3_status) && exact;
            int result = call(flags, exec_mask, instruction_flags,
                              r.template operand<Width / 32>(aliasing_offset),
                              r.template operand<Width / 32>(0), r.template operand<Width / 32>(2),
                              r.template operand<Width / 32>(4), &fp_status);
            if (Width != 64 &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
                !reports_status) {
              EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
              r.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            // FP32 and FP64 support exact numeric results on this domain on both
            // architectures; loose-only entry points reject them. FP64 has separate captured status
            // goldens.
            if (!exact && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
              EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
              r.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
            const bool reporting =
                exec_mask &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
            if (reporting && Width == 64 && gfx12 &&
                !(instruction_flags & RJ_INTERNAL_ARITH_ALU_CLAMP)) {
              EXPECT_EQ(fp_status & ~0x3bu, 0x80000000U);
            } else if (reporting && reports_status) {
              EXPECT_EQ(fp_status & 0x80000000U, 0x80000000U);
            } else {
              EXPECT_EQ(fp_status, 0x80000000U);
            }
            compute_fma_expected<Width>(input, exec_mask, instruction_flags, aliasing_offset,
                                        expected_registers, gfx12, Accumulate);

            expect_fp_result<Width>(input, r, expected_registers, exec_mask, aliasing_offset,
                                    instruction_flags,
                                    Width == 64 ? RJ_INTERNAL_ARITH_SEMANTICS_LOOSE : semantics,
                                    /*atol=*/Width == 64 ? 1e-14 : 1e-5,
                                    /*rtol=*/Width == 64 ? 1e-14 : 1e-6);
          }
        }
      }
    }
  }
}

} // namespace rocjitsu::arith::test
