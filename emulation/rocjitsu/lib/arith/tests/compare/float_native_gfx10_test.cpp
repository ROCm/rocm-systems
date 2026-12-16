// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/registers.h"
#include "compare/rdna_float_compare_test.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// GFX10 raw SDWA selectors must not leak into ordinary or other target APIs.
TEST(CompareSdwaGfx10, StatusMasksAndValidation) {
  uint32_t left[64]{}, right[64]{};
  left[63] = 0x7c010000;  // selected high half is a signaling NaN
  right[63] = 0x00003c00; // selected low half is 1.0
  const uint32_t *a = left, *b = right;
  constexpr uint64_t last = uint64_t{1} << 63;
  constexpr uint64_t unordered = (uint64_t{8} << RJ_INTERNAL_ARITH_CMP_SDWA_PRED_SHIFT) |
                                 (5u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
                                 (4u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT);
  constexpr uint64_t status_flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                                    RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  uint64_t result = ~last;
  uint32_t state = 0x20;
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, last, unordered, &result, a, b,
                                                       &state),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, last);
  EXPECT_EQ(state, 0x21u);
  result = 0x1234;
  for (uint64_t bad : {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_DPP8),
                       uint64_t(7u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT)}) {
    EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, last, unordered | bad,
                                                         &result, nullptr, nullptr, &state),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(result, 0x1234u);
    EXPECT_EQ(state, 0x21u);
  }
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, last, unordered, &result, a, b,
                                                       nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, last, unordered, &result,
                                                       nullptr, b, &state),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(result, 0x1234u);
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                                       last, unordered, &result, a, b, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, last);
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, 0, unordered, &result, nullptr,
                                                       nullptr, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, 0u);
  // A mask may start at any VGPR word; word 31 leaves the Wave64 result 4-byte aligned.
  alignas(8) uint32_t vgpr[64];
  for (auto &word : vgpr) {
    word = 0xdeadbeef;
  }
  auto *odd = reinterpret_cast<uint64_t *>(vgpr + 31);
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(status_flags, 0, unordered, odd, nullptr,
                                                       nullptr, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(vgpr[31], 0u);
  EXPECT_EQ(vgpr[32], 0u);
  constexpr uint64_t truth = (uint64_t{15} << RJ_INTERNAL_ARITH_CMP_SDWA_PRED_SHIFT) |
                             (5u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
                             (4u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT);
  EXPECT_EQ(rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                                       last | 1, truth, odd, nullptr, nullptr,
                                                       nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(vgpr[31], 0x1u);
  EXPECT_EQ(vgpr[32], 0x80000000u);
  EXPECT_EQ(vgpr[30], 0xdeadbeefu);
  EXPECT_EQ(vgpr[33], 0xdeadbeefu);
  EXPECT_EQ(rj_internal_arith_v_cmp_u_f16_w64_gfx1150(status_flags, last, unordered, &result, a, b,
                                                      &state),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(rj_internal_arith_v_cmp_u_f16_w64_gfx12(
                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, last, unordered,
                &result, a, b, &state),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
}

TEST(CompareDppGfx12, ActiveExplicitNullIsRejectedBeforeWrites) {
  uint32_t input[32]{};
  const uint32_t *a = input;
  constexpr uint64_t mode = RJ_INTERNAL_ARITH_DPP8;
  constexpr uint64_t report = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  uint32_t result = 0x55;
  EXPECT_EQ(rj_internal_arith_v_cmp_eq_f32_w32_gfx12(report, 1, mode, &result, a, a, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(result, 0x55u);
  EXPECT_EQ(rj_internal_arith_v_cmp_eq_f32_w32_gfx12(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                                     1, mode, &result, a, a, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, 1u);
  EXPECT_EQ(
      rj_internal_arith_v_cmp_eq_f32_w32_gfx12(report, 0, mode, &result, nullptr, nullptr, nullptr),
      RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, 0u);
}

TEST(CompareRdnaStatus, ExplicitStorageIndependentOfDx10AndData) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall64 =
      int (*)(uint64_t, uint64_t, uint64_t, uint64_t *, RegisterOperand<const uint32_t>,
              RegisterOperand<const uint32_t>, uint32_t *);
  uint32_t input[64]{};
  const uint32_t *operands[]{input, input};
  for (auto fn : {register_case<CaseCall64, rj_internal_arith_v_cmp_f_f64_w64_gfx10>,
                  register_case<CaseCall64, rj_internal_arith_v_cmpx_t_f64_w64_gfx1150>,
                  register_case<CaseCall64, rj_internal_arith_v_cmp_eq_f32_w64_gfx10>,
                  register_case<CaseCall64, rj_internal_arith_v_cmp_u_f64_w64_gfx12>}) {
    for (uint64_t dx10 : {uint64_t{0}, uint64_t{RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}}) {
      if (dx10 && fn == register_case<CaseCall64, rj_internal_arith_v_cmp_u_f64_w64_gfx12>) {
        continue;
      }
      const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | dx10;
      uint64_t result = 0x55;
      EXPECT_EQ(fn(flags, 1, 0, &result, operands, operands, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(result, 0x55u);
      EXPECT_EQ(fn(flags, 0, 0, &result, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, 0u);
      uint32_t status = 0x20;
      for (unsigned repeat = 0; repeat != 2; ++repeat) {
        EXPECT_EQ(fn(flags, 1, 0, &result, operands, operands, &status), RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x20u);
      }
    }
  }
}

// Check constant masks and signaling FP status.
TEST(CompareCmpFF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_f_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_f_f32_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpFF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_f_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_f_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_lt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_lt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_lt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_lt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_eq_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_eq_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_eq_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_eq_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_le_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_le_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_le_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_le_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_gt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_gt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_gt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_gt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_lg_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_lg_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_lg_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_lg_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_ge_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_ge_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_ge_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_ge_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_o_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_o_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_o_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_o_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_u_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_u_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_u_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_u_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nge_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_nge_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nge_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_nge_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nlg_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nlg_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_ngt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_ngt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nle_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_nle_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nle_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_nle_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_neq_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_neq_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_neq_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_neq_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nlt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nlt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f32_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpTF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_t_f32_w32_gfx10,
                                  rj_internal_arith_v_cmp_t_f32_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpTF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_t_f32_w64_gfx10,
                                  rj_internal_arith_v_cmp_t_f32_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxFF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_f_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_f_f32_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxFF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_f_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_f_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_lt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_lt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_eq_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_eq_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_le_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_le_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_le_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_le_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_gt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_gt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_lg_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_lg_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_ge_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_ge_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_o_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_o_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_o_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_o_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_u_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_u_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_u_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_u_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nge_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nge_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nlg_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nlg_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_ngt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_ngt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nle_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nle_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_neq_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_neq_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f32_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nlt_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f32_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nlt_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f32_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxTF32W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_t_f32_w32_gfx10,
                                  rj_internal_arith_v_cmpx_t_f32_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxTF32W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_t_f32_w64_gfx10,
                                  rj_internal_arith_v_cmpx_t_f32_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpFF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_f_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_f_f64_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpFF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_f_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_f_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_lt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_lt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_lt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_lt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_eq_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_eq_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_eq_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_eq_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_le_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_le_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_le_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_le_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_gt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_gt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_gt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_gt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_lg_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_lg_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_lg_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_lg_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_ge_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_ge_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_ge_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_ge_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_o_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_o_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_o_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_o_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_u_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_u_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_u_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_u_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nge_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_nge_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nge_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_nge_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nlg_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nlg_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_ngt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_ngt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nle_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_nle_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nle_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_nle_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_neq_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_neq_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_neq_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_neq_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nlt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nlt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f64_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpTF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_t_f64_w32_gfx10,
                                  rj_internal_arith_v_cmp_t_f64_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpTF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_t_f64_w64_gfx10,
                                  rj_internal_arith_v_cmp_t_f64_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxFF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_f_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_f_f64_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxFF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_f_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_f_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_lt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_lt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_eq_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_eq_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_le_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_le_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_le_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_le_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_gt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_gt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_lg_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_lg_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_ge_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_ge_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_o_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_o_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_o_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_o_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_u_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_u_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_u_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_u_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nge_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nge_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nlg_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nlg_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_ngt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_ngt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nle_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nle_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_neq_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_neq_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f64_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nlt_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f64_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nlt_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f64_w64);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxTF64W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_t_f64_w32_gfx10,
                                  rj_internal_arith_v_cmpx_t_f64_w32);
}

// Check constant masks and signaling FP status.
TEST(CompareCmpxTF64W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_t_f64_w64_gfx10,
                                  rj_internal_arith_v_cmpx_t_f64_w64);
}

// Publishing status must not change a still-needed source lane.
TEST(CompareGfx10StatusAliasing, Arithmetic) {
  Registers<4, 32> r;
  for (int lane = 0; lane < 32; ++lane) {
    r.v[0][lane] = 0x3f800000;
    r.v[2][lane] = 0x3f800000;
  }
  r.v[0][31] = 0x7fc00001;
  uint32_t result = 0;
  ASSERT_EQ(rj_internal_arith_v_cmp_eq_f32_w32_gfx10(
                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                    RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                (1U << 31) | 1U, RJ_INTERNAL_ARITH_ALU_CLAMP, &result, r.v[0], r.v[2], r.v[2]),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, 1U);
  EXPECT_EQ(r.v[2][0], 0x3f800001U);
}

// Leave 0xaa in the stack slots the next compare reuses for spills.
[[gnu::noinline]] void poison_stack() {
  volatile unsigned char bytes[16384];
  for (auto &byte : bytes) {
    byte = 0xaa;
  }
}

// FP64 masks must not pick up stale stack bytes when GCC spills a k register
// around TSan load hooks (GCC 13.3 returned 0xaaaaaa00 for EQ). Numeric-only
// calls take the vector predicate path.
TEST(CompareF64Gfx10, PoisonedStackKeepsLaneMasks) {
  uint32_t zero[2][64]{}, one[2][64]{};
  for (auto &high : one[1]) {
    high = 0x3ff00000;
  }
  const uint32_t *a[]{zero[0], zero[1]}, *b[]{one[0], one[1]};
  for (uint64_t cpu : supported_cpu_levels()) {
    SCOPED_TRACE(cpu);
    const uint64_t numeric = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    uint32_t mask = 0x55;
    poison_stack();
    EXPECT_EQ(rj_internal_arith_v_cmp_eq_f64_w32_gfx10(numeric, ~0u, 0, &mask, a, b, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, 0u);
    mask = 0x55;
    poison_stack();
    EXPECT_EQ(rj_internal_arith_v_cmpx_eq_f64_w32_gfx10(numeric, ~0u, 0, &mask, a, b, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, 0u);
    mask = 0x55;
    poison_stack();
    EXPECT_EQ(rj_internal_arith_v_cmpx_neq_f64_w32_gfx10(numeric, ~0u, 0, &mask, a, b, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(mask, 0xffffffffu);
    uint64_t wide = 0x55;
    poison_stack();
    EXPECT_EQ(
        rj_internal_arith_v_cmp_o_f64_w64_gfx10(numeric, ~uint64_t{0}, 0, &wide, a, b, nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(wide, ~uint64_t{0});
  }
}

} // namespace
