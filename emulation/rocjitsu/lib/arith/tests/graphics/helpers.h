// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Graphics test scenarios, operand aliases, and destination preservation.

#pragma once

#include "common/contracts.h"
#include "common/cpu.h"
#include "common/dpp_reference.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "graphics/cube_reference.h"
#include "graphics/interp16_reference.h"
#include "graphics/interp32_reference.h"
#include "graphics/mullit_reference.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <bit>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith::test {
enum class GraphicsFamily { Cube, Interp16, Interp32, Mullit };

// Check family references, modifiers, aliases and unsupported semantics.
// Cube selection follows the ISA. Interpolation and lighting use numerical
// references in loose mode; ties, signed zeros and special values are explicit.
// loose_only marks a lighting entry point that still refuses strict exact.
template <int Lanes, typename Call>
void check_graphics(Call call, int op, GraphicsFamily family, bool gfx12 = true,
                    bool loose_only = false) {
  const int interpolation = family == GraphicsFamily::Interp16   ? 16
                            : family == GraphicsFamily::Interp32 ? 32
                                                                 : 0;
  const bool lighting = family == GraphicsFamily::Mullit;
  // Lighting has an FP-status output; the other call shapes are identical.
  auto invoke = [&](uint64_t flags, WaveMask<Lanes> exec_mask, uint64_t mode, uint32_t *const *d,
                    const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                    uint32_t *status) {
    if constexpr (std::is_invocable_v<Call, uint64_t, WaveMask<Lanes>, uint64_t, uint32_t *const *,
                                      const uint32_t *const *, const uint32_t *const *,
                                      const uint32_t *const *, uint32_t *>) {
      return call(flags, exec_mask, mode, d, a, b, c, status);
    } else {
      return call(flags, exec_mask, mode, d, a, b, c);
    }
  };
  // Small exact-bit checks distinguish rounding and architecture policies that
  // the general loose numerical comparisons intentionally tolerate.
  for (auto cpu : supported_cpu_levels()) {
    Registers<4, Lanes> r{};
    uint64_t fp = 0;
    uint32_t expected = 0;
    bool check = false;
    if (interpolation == 16) {
      for (int lane = 0; lane < Lanes; ++lane) {
        r.v[0][lane] = 0x3c00;
        r.v[1][lane] = op & 1 ? 0x3a400000 : 0x33c00000;
        r.v[2][lane] = op & 1 ? 0x3f800000 : 0x3c00;
      }
      expected = op & 1 ? (op & 2 ? 0x3c00 : 0x3c01) : (op & 2 ? 0x3f800000 : 0x3f800001);
      check = true;
    } else if (family == GraphicsFamily::Cube && (op == 1 || op == 3)) {
      r.v[0][0] = op == 1 ? 0xbf800000 : 0x7f7fffff;
      r.v[1][0] = 0;
      r.v[2][0] = op == 1 ? 0x7f800001 : 0;
      fp = op == 3 ? RJ_INTERNAL_ARITH_FP_ROUND_ZERO : 0;
      expected = op == 1 ? (gfx12 ? 0x7fc00001 : 0x7f800001) : 0x7f7fffff;
      check = true;
    }
    if (check) {
      // Packed FP16 output preserves the other destination half.
      r.v[3][0] = 0;
      uint32_t status = 0;
      ASSERT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | fp,
                       WaveMask<Lanes>(1), 0, r.v + 3, r.v, r.v + 1, r.v + 2, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[3][0], expected);
    }
  }
  Registers<4, Lanes> input;
  std::minstd_rand random;
  for (int reg = 0; reg < 4; ++reg) {
    for (int lane = 0; lane < Lanes; ++lane) {
      input.v[reg][lane] =
          interpolation == 16 && (reg == 0 || (reg == 2 && !(op & 1)))
              ? uint32_t(random_f16_bits(random)) | (uint32_t(random_f16_bits(random)) << 16)
              : random_f32_bits(random);
    }
  }
  // Add exceptional values and equal magnitudes explicitly; random finite inputs alone rarely
  // exercise these branches.
  for (int reg = 0; reg < 3; ++reg) {
    input.v[reg][reg * 4] =
        interpolation == 16 && (reg == 0 || (reg == 2 && !(op & 1))) ? 0x7e007e00U : 0x7fc00000U;
    input.v[reg][reg * 4 + 1] =
        interpolation == 16 && (reg == 0 || (reg == 2 && !(op & 1))) ? 0x7c007c00U : 0x7f800000U;
    input.v[reg][15] = 0;
    input.v[reg][16] = 0x80000000U;
    if (!interpolation) {
      input.v[reg][17] = 0x3f800000U;
    }
  }
  uint64_t modifiers = interpolation ? RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                           RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_CLAMP
                                     : 0x1ff;
  if (interpolation == 16) {
    modifiers |= RJ_INTERNAL_ARITH_ALU_HIGH_A |
                 (op & 1 ? RJ_INTERNAL_ARITH_ALU_HIGH_D : RJ_INTERNAL_ARITH_ALU_HIGH_C);
  }
  for (auto cpu : supported_cpu_levels()) {
    for (auto semantics : semantics_modes()) {
      for (int scenario = 0; scenario < 40; ++scenario) {
        for (int d : {0, 1, 2, 3}) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << '/' << semantics << '/' << scenario << '/' << d);
          auto actual = input;
          auto exec_mask = exec_mask_for_case<Lanes>(scenario);
          uint64_t mode = interpolation == 16   ? interp16_mode(op, scenario * 7 % 64)
                          : interpolation == 32 ? interp32_mode(scenario % 16)
                                                : uint64_t(scenario * 37) & 0x1ff;
          if (!interpolation && scenario >= 33) {
            mode |= dpp_modes[scenario - 33];
          }
          uint64_t guest =
              (!interpolation && scenario % 3 == 0 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                                   : 0) |
              (scenario % 3 == 1 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
          uint32_t status = 0x80000000U;
          int error = invoke(cpu | semantics | guest, exec_mask, mode, actual.v + d, actual.v,
                             actual.v + 1, actual.v + 2, &status);
          int expected_error = RJ_INTERNAL_ARITH_SUCCESS;
          if (lighting && loose_only && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
            expected_error = RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
          }
          if (lighting && loose_only &&
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            expected_error = RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
          }
          ASSERT_EQ(error, expected_error);
          EXPECT_EQ(status, 0x80000000U);
          if (error) {
            actual.expect_preserved(input, 0, 0);
            continue;
          }
          for (int lane = 0; lane < Lanes; ++lane) {
            int source = lane;
            bool enabled = (mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16))
                               ? dpp_source(mode, exec_mask, lane, source)
                               : bool((exec_mask >> lane) & 1);
            if (!enabled) {
              EXPECT_EQ(actual.v[d][lane], input.v[d][lane]);
              continue;
            }
            uint32_t a = source < 0 ? 0 : input.v[0][source], expected;
            if (interpolation == 16) {
              expected =
                  interp16_reference(op, input.v[0], input.v[1], input.v[2], input.v[d][lane], lane,
                                     scenario * 7 % 64, guest & RJ_INTERNAL_ARITH_FP16_OVFL);
            } else if (interpolation == 32) {
              expected = std::bit_cast<uint32_t>(
                  interp32_reference(op, input.v[0], input.v[1], input.v[2], lane, scenario % 16));
            } else if (lighting) {
              expected = mullit_reference(a, input.v[1][lane], input.v[2][lane], uint32_t(mode),
                                          !gfx12, guest);
            } else {
              expected =
                  cube_reference(op, a, input.v[1][lane], input.v[2][lane], uint32_t(mode), gfx12);
            }
            // P2 writes one FP16 halfword: compare its numeric value tolerantly but require the
            // other half to remain bit-identical.
            if (interpolation == 16 && (op & 1)) {
              int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
              EXPECT_EQ(actual.v[d][lane] & ~(0xffffU << shift), expected & ~(0xffffU << shift));
              expect_f32(std::bit_cast<uint32_t>(f16_value(uint16_t(actual.v[d][lane] >> shift))),
                         f16_value(uint16_t(expected >> shift)), RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                         /*atol=*/0x1p-24f, /*rtol=*/1e-3f);
            } else {
              expect_f32(actual.v[d][lane], std::bit_cast<float>(expected),
                         !interpolation && !lighting ? semantics
                                                     : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                         /*atol=*/1e-44f, /*rtol=*/2e-7f);
            }
          }
          actual.expect_preserved(input, d, 1);
        }
      }
    }
  }
  auto unchanged = input;
  auto invalid = [&](uint64_t flags, uint64_t mode) {
    uint32_t status = 0x80000000U;
    int result = invoke(flags, WaveMask<Lanes>(~WaveMask<Lanes>(0)), mode, unchanged.v + 3,
                        unchanged.v, unchanged.v + 1, unchanged.v + 2, &status);
    unchanged.expect_preserved(input, 0, 0);
    EXPECT_EQ(status, 0x80000000U);
    return result;
  };
  if (interpolation) {
    expect_alu_invalid_flags<false>(invalid, modifiers);
  } else {
    expect_alu_invalid_flags<true>(invalid, modifiers);
  }
}
} // namespace rocjitsu::arith::test
