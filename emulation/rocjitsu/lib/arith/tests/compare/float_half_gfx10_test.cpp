// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Gfx10 FP16 masks and mode-3 status across both waves.
#include "compare/rdna_float_compare_test.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpFF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_f_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_f_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpFF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_f_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_f_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_lt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_lt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_lt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_lt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_eq_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_eq_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpEqF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_eq_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_eq_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_le_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_le_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_le_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_le_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_gt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_gt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_gt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_gt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_lg_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_lg_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpLgF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_lg_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_lg_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_ge_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_ge_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpGeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_ge_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_ge_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_o_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_o_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpOF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_o_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_o_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_u_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_u_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpUF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_u_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_u_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nge_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_nge_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nge_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_nge_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nlg_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNlgF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nlg_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlg_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_ngt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNgtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_ngt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_ngt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nle_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_nle_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNleF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nle_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_nle_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_neq_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_neq_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNeqF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_neq_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_neq_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nlt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpNltF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nlt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_nlt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpTF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_t_f16_w32_gfx10,
                                  rj_internal_arith_v_cmp_t_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpTF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_t_f16_w64_gfx10,
                                  rj_internal_arith_v_cmp_t_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxFF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_f_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_f_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxFF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_f_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_f_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_lt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_lt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_eq_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxEqF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_eq_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_eq_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_le_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_le_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_le_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_le_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_gt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_gt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_gt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_lg_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxLgF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_lg_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_lg_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_ge_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxGeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_ge_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ge_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_o_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_o_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxOF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_o_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_o_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_u_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_u_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxUF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_u_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_u_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nge_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgeF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nge_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nge_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nlg_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNlgF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nlg_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlg_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_ngt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNgtF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_ngt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_ngt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nle_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNleF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nle_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nle_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_neq_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNeqF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_neq_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_neq_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nlt_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxNltF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nlt_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_nlt_f16_w64);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxTF16W32Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_t_f16_w32_gfx10,
                                  rj_internal_arith_v_cmpx_t_f16_w32);
}

// Check the numeric mask and DX10_CLAMP-controlled status.
TEST(CompareCmpxTF16W64Gfx10, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_t_f16_w64_gfx10,
                                  rj_internal_arith_v_cmpx_t_f16_w64);
}
} // namespace
