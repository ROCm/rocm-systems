// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Check output flushing, masked writes and overlap for gfx1150 dual DX9 multiplication.
#include "common/cpu.h"
#include "common/registers.h"
#include "rj_arith/detail/rj_arith_dual.h"

#include <gtest/gtest.h>

// Legacy native multiplication flushes after rounding, so a rounded minimum normal survives.
TEST(DualGfx1150, Dx9PostRoundFlushing) {
  struct Case {
    uint32_t a, b, expected[4];
  };
  const Case cases[] = {
      {0x00800000, 0x3f7fffff, {0x00800000, 0x00800000, 0, 0}},
      {0x80800000, 0x3f7fffff, {0x80800000, 0x80000000, 0x80800000, 0x80000000}},
      {0x80000000, 0x7f800123, {0, 0, 0, 0}},
      {0x7f800123, 0x3f800000, {0x7fc00123, 0x7fc00123, 0x7fc00123, 0x7fc00123}},
  };
  for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
    uint32_t status = 0x100;
    EXPECT_EQ(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150(semantics, 0, 0, nullptr,
                                                                    nullptr, nullptr, &status),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    EXPECT_EQ(status, 0x100U);
  }
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint32_t rounding = 0; rounding < 4; ++rounding) {
      for (const auto &test : cases) {
        for (uint32_t exec_mask : {0U, 0x80000001U, UINT32_MAX}) {
          for (int aliasing_offset : {0, 1, 3}) {
            rocjitsu::arith::test::Registers<4, 32> input;
            for (int lane = 0; lane < 32; ++lane) {
              input.v[0][lane] = test.a;
              input.v[1][lane] = test.b;
            }
            auto before = input;
            uint32_t status = 0x100;
            ASSERT_EQ(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150(
                          cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                              (uint64_t(rounding) << 24),
                          exec_mask, 0, input.v[aliasing_offset], input.v[0], input.v[1], &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < 32; ++lane) {
              EXPECT_EQ(input.v[aliasing_offset][lane], (exec_mask & (1U << lane))
                                                            ? test.expected[rounding]
                                                            : before.v[aliasing_offset][lane]);
            }
            input.expect_preserved(before, aliasing_offset, 1);
            EXPECT_EQ(status, 0x100U);
          }
        }
      }
    }
  }
}

// Loose MUL can publish directly while retaining post-round output flushing and aliases.
TEST(DualGfx1150, LooseDx9OutputFlushing) {
  using namespace rocjitsu::arith::test;
  Registers<4, 32> input;
  for (int lane = 0; lane < 32; ++lane) {
    input.v[0][lane] = (lane & 1 ? 0x80000000U : 0) | 0x00800000U;
    input.v[1][lane] = lane == 0 ? 0x3f7fffffU : 0x3f000000U;
  }
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint32_t exec_mask : {0U, 0x80000001U, UINT32_MAX}) {
      for (int aliasing_offset : {0, 1, 3}) {
        auto actual = input;
        uint32_t status = 0x100;
        ASSERT_EQ(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150(
                      cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                      exec_mask, 0, actual.v[aliasing_offset], actual.v[0], actual.v[1], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(actual.v[aliasing_offset][lane],
                    (exec_mask & (1U << lane))
                        ? (lane == 0 ? 0x00800000U : input.v[0][lane] & 0x80000000U)
                        : input.v[aliasing_offset][lane]);
        }
        actual.expect_preserved(input, aliasing_offset, 1);
        EXPECT_EQ(status, 0x100U);
      }
    }
  }
}
