// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for combined shift, boolean, and three-input integer operations.

#include "integer/combined_test.h"
#include "rj_arith/detail/rj_arith_integer.h"
#include "rj_cpu/rj_cpu.h"

#include <gtest/gtest.h>

// Check combined integer operations with routing and aliases.
TEST(IntegerLshlAddU32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_lshl_add_u32_w32,
                                               rocjitsu::arith::test::Ternary::LshlAdd);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerLshlAddU32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_lshl_add_u32_w64,
                                               rocjitsu::arith::test::Ternary::LshlAdd);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerAddLshlU32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_add_lshl_u32_w32,
                                               rocjitsu::arith::test::Ternary::AddLshl);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerAddLshlU32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_add_lshl_u32_w64,
                                               rocjitsu::arith::test::Ternary::AddLshl);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerLshlOrB32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_lshl_or_b32_w32,
                                               rocjitsu::arith::test::Ternary::LshlOr);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerLshlOrB32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_lshl_or_b32_w64,
                                               rocjitsu::arith::test::Ternary::LshlOr);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerAndOrB32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_and_or_b32_w32,
                                               rocjitsu::arith::test::Ternary::AndOr);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerAndOrB32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_and_or_b32_w64,
                                               rocjitsu::arith::test::Ternary::AndOr);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerOr3B32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_or3_b32_w32,
                                               rocjitsu::arith::test::Ternary::Or3);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerOr3B32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_or3_b32_w64,
                                               rocjitsu::arith::test::Ternary::Or3);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerXor3B32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_xor3_b32_w32,
                                               rocjitsu::arith::test::Ternary::Xor3);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerXor3B32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_xor3_b32_w64,
                                               rocjitsu::arith::test::Ternary::Xor3);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerXadU32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_xad_u32_w32,
                                               rocjitsu::arith::test::Ternary::Xad);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerXadU32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_xad_u32_w64,
                                               rocjitsu::arith::test::Ternary::Xad);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerLerpU8W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_lerp_u8_w32,
                                               rocjitsu::arith::test::Ternary::Lerp);
}

// Check combined integer operations with routing and aliases.
TEST(IntegerLerpU8W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_lerp_u8_w64,
                                               rocjitsu::arith::test::Ternary::Lerp);
}

// Full-width multiply-add wraps, including when CLAMP is set.
TEST(IntegerMadU32W32, Arithmetic) {
  rocjitsu::arith::test::check_combined<32, 3>(rj_internal_arith_v_mad_u32_w32,
                                               rocjitsu::arith::test::Ternary::Mad);
}

// Full-width multiply-add wraps, including when CLAMP is set.
TEST(IntegerMadU32W64, Arithmetic) {
  rocjitsu::arith::test::check_combined<64, 3>(rj_internal_arith_v_mad_u32_w64,
                                               rocjitsu::arith::test::Ternary::Mad);
}

TEST(IntegerAddLshlU32W32, ScalarAddendAndConstantShift) {
  const uint64_t max_cpu = rj_internal_cpu_init_flags(nullptr) & RJ_INTERNAL_CPU_LEVEL_MASK;
  for (uint64_t cpu = RJ_INTERNAL_CPU_BASELINE; cpu <= max_cpu; ++cpu) {
    EXPECT_EQ(rj_internal_arith_v_add_lshl_u32_s_v_2_w32(cpu, 0, nullptr, 1, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint32_t mask : {0xffffffffu, 0x80001001u, 0x55555555u}) {
      constexpr uint32_t scalar = 0x8000003du;
      uint32_t result[32], expected[32], scalar_lanes[32], shift_lanes[32];
      for (uint32_t lane = 0; lane < 32; ++lane) {
        expected[lane] = result[lane] = 0xf5831ea5u * lane;
        scalar_lanes[lane] = scalar;
        shift_lanes[lane] = 2;
      }
      uint32_t *d = expected;
      const uint32_t *a = scalar_lanes, *b = expected, *c = shift_lanes;
      ASSERT_EQ(rj_internal_arith_v_add_lshl_u32_w32(cpu, mask, 0, &d, &a, &b, &c),
                RJ_INTERNAL_ARITH_SUCCESS);
      ASSERT_EQ(rj_internal_arith_v_add_lshl_u32_s_v_2_w32(cpu, mask, result, scalar, result),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(result[lane], expected[lane]);
      }
    }
  }
}
