// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for floating-point class predicates and their lane-mask results.

#include "compare/class_test.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_compare.h"

#include <cmath>
#include <gtest/gtest.h>

// Check class predicates and result masks.
TEST(CompareCmpClassF16W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<16, 32>(rj_internal_arith_v_cmp_class_f16_w32);
  rocjitsu::arith::test::check_class_compare<16, 32>(rj_internal_arith_v_cmp_class_f16_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpClassF32W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<32, 32>(rj_internal_arith_v_cmp_class_f32_w32);
  rocjitsu::arith::test::check_class_compare<32, 32>(rj_internal_arith_v_cmp_class_f32_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpClassF64W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<64, 32>(rj_internal_arith_v_cmp_class_f64_w32);
  rocjitsu::arith::test::check_class_compare<64, 32>(rj_internal_arith_v_cmp_class_f64_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF16W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<16, 32>(rj_internal_arith_v_cmpx_class_f16_w32);
  rocjitsu::arith::test::check_class_compare<16, 32>(rj_internal_arith_v_cmpx_class_f16_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF32W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<32, 32>(rj_internal_arith_v_cmpx_class_f32_w32);
  rocjitsu::arith::test::check_class_compare<32, 32>(rj_internal_arith_v_cmpx_class_f32_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF64W32, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<64, 32>(rj_internal_arith_v_cmpx_class_f64_w32);
  rocjitsu::arith::test::check_class_compare<64, 32>(rj_internal_arith_v_cmpx_class_f64_w32_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpClassF16W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<16, 64>(rj_internal_arith_v_cmp_class_f16_w64);
  rocjitsu::arith::test::check_class_compare<16, 64>(rj_internal_arith_v_cmp_class_f16_w64_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpClassF32W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<32, 64>(rj_internal_arith_v_cmp_class_f32_w64);
  rocjitsu::arith::test::check_class_compare<32, 64>(rj_internal_arith_v_cmp_class_f32_w64_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpClassF64W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<64, 64>(rj_internal_arith_v_cmp_class_f64_w64);
  rocjitsu::arith::test::check_class_compare<64, 64>(rj_internal_arith_v_cmp_class_f64_w64_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF16W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<16, 64>(rj_internal_arith_v_cmpx_class_f16_w64);
  rocjitsu::arith::test::check_class_compare<16, 64>(rj_internal_arith_v_cmpx_class_f16_w64_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF32W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<32, 64>(rj_internal_arith_v_cmpx_class_f32_w64);
  rocjitsu::arith::test::check_class_compare<32, 64>(rj_internal_arith_v_cmpx_class_f32_w64_gfx12,
                                                     true);
}

// Check class predicates and result masks.
TEST(CompareCmpxClassF64W64, Arithmetic) {
  rocjitsu::arith::test::check_class_compare<64, 64>(rj_internal_arith_v_cmpx_class_f64_w64);
  rocjitsu::arith::test::check_class_compare<64, 64>(rj_internal_arith_v_cmpx_class_f64_w64_gfx12,
                                                     true);
}

namespace {
template <typename Mask, typename Function> void check_sdwa_class(Function function, int bits) {
  constexpr unsigned lanes = sizeof(Mask) * 8;
  const Mask exec = Mask{1} | (Mask{1} << (lanes - 1));
  constexpr uint32_t byte2_word1 = (2u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
                                   (5u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT);
  alignas(8) uint32_t left[lanes]{}, right[lanes]{};
  const uint32_t *a = left, *b = right;
  for (uint64_t policy : {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, rocjitsu::arith::test::kStrictNan,
                          rocjitsu::arith::test::kStrictFpStatus}) {
    left[0] = 0x00800000;
    left[lanes - 1] = 0;
    right[0] = (RJ_INTERNAL_ARITH_CLASS_QNAN | RJ_INTERNAL_ARITH_CLASS_NEG_SUBNORMAL) << 16;
    right[lanes - 1] = RJ_INTERNAL_ARITH_CLASS_NEG_ZERO << 16;
    Mask mask{};
    ASSERT_EQ(function(policy, exec,
                       byte2_word1 | RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A,
                       &mask, a, b),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, exec);
    // Sign extending byte 0x80 yields a quiet NaN in both FP16 and FP32.
    right[0] = RJ_INTERNAL_ARITH_CLASS_QNAN << 16;
    ASSERT_EQ(function(policy, exec,
                       byte2_word1 | RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_A |
                           RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B |
                           RJ_INTERNAL_ARITH_ALU_NEG_A,
                       reinterpret_cast<Mask *>(left), a, b),
              RJ_INTERNAL_ARITH_SUCCESS);
    Mask aliased;
    __builtin_memcpy(&aliased, left, sizeof aliased);
    EXPECT_EQ(aliased, exec);
    // Empty EXEC still commits an empty predicate and validates controls.
    EXPECT_EQ(function(policy, Mask{}, byte2_word1, &mask, nullptr, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, Mask{});
    for (uint64_t bad :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP),
          uint64_t{7} << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT,
          uint64_t{7} << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT, RJ_INTERNAL_ARITH_DPP8}) {
      mask = exec;
      EXPECT_EQ(function(policy, Mask{}, bad, &mask, nullptr, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(mask, exec);
    }
    EXPECT_EQ(function(policy, Mask{}, 0, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(function(policy, exec, 0, &mask, nullptr, b), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    left[0] = bits == 16 ? 0xbc003c00 : 0xbf800000;
    right[0] = bits == 16 ? (RJ_INTERNAL_ARITH_CLASS_NEG_NORMAL << 16)
                          : RJ_INTERNAL_ARITH_CLASS_NEG_NORMAL;
    uint64_t sel = bits == 16 ? 5 : 6;
    EXPECT_EQ(function(policy, Mask{1},
                       (sel << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
                           (sel << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT),
                       &mask, a, b),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, Mask{1});
  }
}
} // namespace

TEST(CompareClassSdwa, SelectsBeforeSignsAndPreservesAliasedInputs) {
  check_sdwa_class<uint32_t>(rj_internal_arith_v_cmp_class_sdwa_f16_w32_gfx10, 16);
  check_sdwa_class<uint64_t>(rj_internal_arith_v_cmp_class_sdwa_f16_w64_gfx10, 16);
  check_sdwa_class<uint32_t>(rj_internal_arith_v_cmp_class_sdwa_f32_w32_gfx10, 32);
  check_sdwa_class<uint64_t>(rj_internal_arith_v_cmp_class_sdwa_f32_w64_gfx10, 32);
}
