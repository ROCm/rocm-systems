// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/registers.h"
#include "compare/rdna_float_compare_test.h"

namespace {
using namespace rocjitsu::arith::test;

// Check this predicate's binding, numeric mask and mode-3 causes.
TEST(CompareCmpFF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_f_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_f_f16_w32);
}

TEST(CompareCmpFF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_f_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_f_f16_w64);
}

TEST(CompareCmpLtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_lt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f16_w32);
}

TEST(CompareCmpLtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_lt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f16_w64);
}

TEST(CompareCmpEqF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_eq_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f16_w32);
}

TEST(CompareCmpEqF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_eq_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f16_w64);
}

TEST(CompareCmpLeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_le_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_le_f16_w32);
}

TEST(CompareCmpLeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_le_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_le_f16_w64);
}

TEST(CompareCmpGtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_gt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f16_w32);
}

TEST(CompareCmpGtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_gt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f16_w64);
}

TEST(CompareCmpLgF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_lg_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f16_w32);
}

TEST(CompareCmpLgF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_lg_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f16_w64);
}

TEST(CompareCmpGeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_ge_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f16_w32);
}

TEST(CompareCmpGeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_ge_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f16_w64);
}

TEST(CompareCmpOF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_o_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_o_f16_w32);
}

TEST(CompareCmpOF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_o_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_o_f16_w64);
}

TEST(CompareCmpUF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_u_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_u_f16_w32);
}

TEST(CompareCmpUF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_u_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_u_f16_w64);
}

TEST(CompareCmpNgeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nge_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f16_w32);
}

TEST(CompareCmpNgeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nge_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f16_w64);
}

TEST(CompareCmpNlgF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nlg_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f16_w32);
}

TEST(CompareCmpNlgF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nlg_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f16_w64);
}

TEST(CompareCmpNgtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_ngt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f16_w32);
}

TEST(CompareCmpNgtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_ngt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f16_w64);
}

TEST(CompareCmpNleF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nle_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f16_w32);
}

TEST(CompareCmpNleF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nle_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f16_w64);
}

TEST(CompareCmpNeqF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_neq_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f16_w32);
}

TEST(CompareCmpNeqF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_neq_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f16_w64);
}

TEST(CompareCmpNltF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_nlt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f16_w32);
}

TEST(CompareCmpNltF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_nlt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f16_w64);
}

TEST(CompareCmpTF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmp_t_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmp_t_f16_w32);
}

TEST(CompareCmpTF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmp_t_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmp_t_f16_w64);
}

TEST(CompareCmpxFF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_f_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f16_w32);
}

TEST(CompareCmpxFF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_f_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f16_w64);
}

TEST(CompareCmpxLtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_lt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f16_w32);
}

TEST(CompareCmpxLtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_lt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f16_w64);
}

TEST(CompareCmpxEqF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_eq_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f16_w32);
}

TEST(CompareCmpxEqF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_eq_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f16_w64);
}

TEST(CompareCmpxLeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_le_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f16_w32);
}

TEST(CompareCmpxLeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_le_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f16_w64);
}

TEST(CompareCmpxGtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_gt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f16_w32);
}

TEST(CompareCmpxGtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_gt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f16_w64);
}

TEST(CompareCmpxLgF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_lg_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f16_w32);
}

TEST(CompareCmpxLgF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_lg_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f16_w64);
}

TEST(CompareCmpxGeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_ge_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f16_w32);
}

TEST(CompareCmpxGeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_ge_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f16_w64);
}

TEST(CompareCmpxOF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_o_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f16_w32);
}

TEST(CompareCmpxOF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_o_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f16_w64);
}

TEST(CompareCmpxUF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_u_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f16_w32);
}

TEST(CompareCmpxUF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_u_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f16_w64);
}

TEST(CompareCmpxNgeF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nge_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f16_w32);
}

TEST(CompareCmpxNgeF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nge_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f16_w64);
}

TEST(CompareCmpxNlgF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nlg_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f16_w32);
}

TEST(CompareCmpxNlgF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nlg_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f16_w64);
}

TEST(CompareCmpxNgtF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_ngt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f16_w32);
}

TEST(CompareCmpxNgtF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_ngt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f16_w64);
}

TEST(CompareCmpxNleF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nle_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f16_w32);
}

TEST(CompareCmpxNleF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nle_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f16_w64);
}

TEST(CompareCmpxNeqF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_neq_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f16_w32);
}

TEST(CompareCmpxNeqF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_neq_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f16_w64);
}

TEST(CompareCmpxNltF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_nlt_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f16_w32);
}

TEST(CompareCmpxNltF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_nlt_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f16_w64);
}

TEST(CompareCmpxTF16W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 32>(rj_internal_arith_v_cmpx_t_f16_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f16_w32);
}

TEST(CompareCmpxTF16W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<16, 64>(rj_internal_arith_v_cmpx_t_f16_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f16_w64);
}

TEST(CompareCmpFF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_f_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_f_f32_w32);
}

TEST(CompareCmpFF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_f_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_f_f32_w64);
}

TEST(CompareCmpLtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_lt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f32_w32);
}

TEST(CompareCmpLtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_lt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f32_w64);
}

TEST(CompareCmpEqF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_eq_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f32_w32);
}

TEST(CompareCmpEqF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_eq_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f32_w64);
}

TEST(CompareCmpLeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_le_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_le_f32_w32);
}

TEST(CompareCmpLeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_le_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_le_f32_w64);
}

TEST(CompareCmpGtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_gt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f32_w32);
}

TEST(CompareCmpGtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_gt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f32_w64);
}

TEST(CompareCmpLgF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_lg_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f32_w32);
}

TEST(CompareCmpLgF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_lg_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f32_w64);
}

TEST(CompareCmpGeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_ge_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f32_w32);
}

TEST(CompareCmpGeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_ge_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f32_w64);
}

TEST(CompareCmpOF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_o_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_o_f32_w32);
}

TEST(CompareCmpOF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_o_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_o_f32_w64);
}

TEST(CompareCmpUF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_u_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_u_f32_w32);
}

TEST(CompareCmpUF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_u_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_u_f32_w64);
}

TEST(CompareCmpNgeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nge_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f32_w32);
}

TEST(CompareCmpNgeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nge_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f32_w64);
}

TEST(CompareCmpNlgF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nlg_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f32_w32);
}

TEST(CompareCmpNlgF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nlg_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f32_w64);
}

TEST(CompareCmpNgtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_ngt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f32_w32);
}

TEST(CompareCmpNgtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_ngt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f32_w64);
}

TEST(CompareCmpNleF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nle_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f32_w32);
}

TEST(CompareCmpNleF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nle_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f32_w64);
}

TEST(CompareCmpNeqF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_neq_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f32_w32);
}

TEST(CompareCmpNeqF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_neq_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f32_w64);
}

TEST(CompareCmpNltF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_nlt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f32_w32);
}

TEST(CompareCmpNltF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_nlt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f32_w64);
}

TEST(CompareCmpTF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmp_t_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmp_t_f32_w32);
}

TEST(CompareCmpTF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmp_t_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmp_t_f32_w64);
}

TEST(CompareCmpxFF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_f_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f32_w32);
}

TEST(CompareCmpxFF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_f_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f32_w64);
}

TEST(CompareCmpxLtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_lt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f32_w32);
}

TEST(CompareCmpxLtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_lt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f32_w64);
}

TEST(CompareCmpxEqF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_eq_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f32_w32);
}

TEST(CompareCmpxEqF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_eq_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f32_w64);
}

TEST(CompareCmpxLeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_le_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f32_w32);
}

TEST(CompareCmpxLeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_le_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f32_w64);
}

TEST(CompareCmpxGtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_gt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f32_w32);
}

TEST(CompareCmpxGtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_gt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f32_w64);
}

TEST(CompareCmpxLgF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_lg_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f32_w32);
}

TEST(CompareCmpxLgF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_lg_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f32_w64);
}

TEST(CompareCmpxGeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_ge_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f32_w32);
}

TEST(CompareCmpxGeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_ge_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f32_w64);
}

TEST(CompareCmpxOF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_o_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f32_w32);
}

TEST(CompareCmpxOF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_o_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f32_w64);
}

TEST(CompareCmpxUF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_u_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f32_w32);
}

TEST(CompareCmpxUF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_u_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f32_w64);
}

TEST(CompareCmpxNgeF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nge_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f32_w32);
}

TEST(CompareCmpxNgeF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nge_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f32_w64);
}

TEST(CompareCmpxNlgF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nlg_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f32_w32);
}

TEST(CompareCmpxNlgF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nlg_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f32_w64);
}

TEST(CompareCmpxNgtF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_ngt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f32_w32);
}

TEST(CompareCmpxNgtF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_ngt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f32_w64);
}

TEST(CompareCmpxNleF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nle_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f32_w32);
}

TEST(CompareCmpxNleF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nle_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f32_w64);
}

TEST(CompareCmpxNeqF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_neq_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f32_w32);
}

TEST(CompareCmpxNeqF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_neq_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f32_w64);
}

TEST(CompareCmpxNltF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_nlt_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f32_w32);
}

TEST(CompareCmpxNltF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_nlt_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f32_w64);
}

TEST(CompareCmpxTF32W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 32>(rj_internal_arith_v_cmpx_t_f32_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f32_w32);
}

TEST(CompareCmpxTF32W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<32, 64>(rj_internal_arith_v_cmpx_t_f32_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f32_w64);
}

TEST(CompareCmpFF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_f_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_f_f64_w32);
}

TEST(CompareCmpFF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_f_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_f_f64_w64);
}

TEST(CompareCmpLtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_lt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f64_w32);
}

TEST(CompareCmpLtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_lt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lt_f64_w64);
}

TEST(CompareCmpEqF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_eq_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f64_w32);
}

TEST(CompareCmpEqF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_eq_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_eq_f64_w64);
}

TEST(CompareCmpLeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_le_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_le_f64_w32);
}

TEST(CompareCmpLeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_le_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_le_f64_w64);
}

TEST(CompareCmpGtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_gt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f64_w32);
}

TEST(CompareCmpGtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_gt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_gt_f64_w64);
}

TEST(CompareCmpLgF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_lg_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f64_w32);
}

TEST(CompareCmpLgF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_lg_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_lg_f64_w64);
}

TEST(CompareCmpGeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_ge_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f64_w32);
}

TEST(CompareCmpGeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_ge_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ge_f64_w64);
}

TEST(CompareCmpOF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_o_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_o_f64_w32);
}

TEST(CompareCmpOF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_o_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_o_f64_w64);
}

TEST(CompareCmpUF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_u_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_u_f64_w32);
}

TEST(CompareCmpUF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_u_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_u_f64_w64);
}

TEST(CompareCmpNgeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nge_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f64_w32);
}

TEST(CompareCmpNgeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nge_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nge_f64_w64);
}

TEST(CompareCmpNlgF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nlg_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f64_w32);
}

TEST(CompareCmpNlgF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nlg_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlg_f64_w64);
}

TEST(CompareCmpNgtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_ngt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f64_w32);
}

TEST(CompareCmpNgtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_ngt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_ngt_f64_w64);
}

TEST(CompareCmpNleF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nle_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f64_w32);
}

TEST(CompareCmpNleF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nle_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nle_f64_w64);
}

TEST(CompareCmpNeqF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_neq_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f64_w32);
}

TEST(CompareCmpNeqF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_neq_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_neq_f64_w64);
}

TEST(CompareCmpNltF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_nlt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f64_w32);
}

TEST(CompareCmpNltF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_nlt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_nlt_f64_w64);
}

TEST(CompareCmpTF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmp_t_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmp_t_f64_w32);
}

TEST(CompareCmpTF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmp_t_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmp_t_f64_w64);
}

TEST(CompareCmpxFF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_f_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f64_w32);
}

TEST(CompareCmpxFF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_f_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_f_f64_w64);
}

TEST(CompareCmpxLtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_lt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f64_w32);
}

TEST(CompareCmpxLtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_lt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lt_f64_w64);
}

TEST(CompareCmpxEqF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_eq_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f64_w32);
}

TEST(CompareCmpxEqF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_eq_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_eq_f64_w64);
}

TEST(CompareCmpxLeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_le_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f64_w32);
}

TEST(CompareCmpxLeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_le_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_le_f64_w64);
}

TEST(CompareCmpxGtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_gt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f64_w32);
}

TEST(CompareCmpxGtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_gt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_gt_f64_w64);
}

TEST(CompareCmpxLgF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_lg_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f64_w32);
}

TEST(CompareCmpxLgF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_lg_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_lg_f64_w64);
}

TEST(CompareCmpxGeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_ge_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f64_w32);
}

TEST(CompareCmpxGeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_ge_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ge_f64_w64);
}

TEST(CompareCmpxOF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_o_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f64_w32);
}

TEST(CompareCmpxOF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_o_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_o_f64_w64);
}

TEST(CompareCmpxUF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_u_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f64_w32);
}

TEST(CompareCmpxUF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_u_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_u_f64_w64);
}

TEST(CompareCmpxNgeF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nge_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f64_w32);
}

TEST(CompareCmpxNgeF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nge_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nge_f64_w64);
}

TEST(CompareCmpxNlgF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nlg_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f64_w32);
}

TEST(CompareCmpxNlgF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nlg_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlg_f64_w64);
}

TEST(CompareCmpxNgtF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_ngt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f64_w32);
}

TEST(CompareCmpxNgtF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_ngt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_ngt_f64_w64);
}

TEST(CompareCmpxNleF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nle_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f64_w32);
}

TEST(CompareCmpxNleF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nle_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nle_f64_w64);
}

TEST(CompareCmpxNeqF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_neq_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f64_w32);
}

TEST(CompareCmpxNeqF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_neq_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_neq_f64_w64);
}

TEST(CompareCmpxNltF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_nlt_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f64_w32);
}

TEST(CompareCmpxNltF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_nlt_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_nlt_f64_w64);
}

TEST(CompareCmpxTF64W32Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 32>(rj_internal_arith_v_cmpx_t_f64_w32_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f64_w32);
}

TEST(CompareCmpxTF64W64Gfx1150, Arithmetic) {
  check_pre_gfx12_compare<64, 64>(rj_internal_arith_v_cmpx_t_f64_w64_gfx1150,
                                  rj_internal_arith_v_cmpx_t_f64_w64);
}

// A status output overlapping B must not change any later source reads.

// Literal upper-half NaNs independently check the new full-wave SIMD mask width.
TEST(CompareGfx1150UpperNaN, Arithmetic) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall64 =
      int (*)(uint64_t, uint64_t, uint64_t, uint64_t *, RegisterOperand<const uint32_t>,
              RegisterOperand<const uint32_t>, uint32_t *);
  using Call = CaseCall64;
  struct Format {
    int bits;
    Call call;
    uint64_t one, quiet;
  };
  const Format formats[] = {
      {16, register_case<CaseCall64, rj_internal_arith_v_cmp_u_f16_w64_gfx1150>, 0x3c00, 0x7e01},
      {32, register_case<CaseCall64, rj_internal_arith_v_cmp_u_f32_w64_gfx1150>, 0x3f800000,
       0x7fc00001},
      {64, register_case<CaseCall64, rj_internal_arith_v_cmp_u_f64_w64_gfx1150>,
       0x3ff0000000000000ULL, 0x7ff8000000000001ULL},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &format : formats) {
      Registers<4, 64> input;
      for (int lane = 0; lane < 64; ++lane) {
        write_compare_operand(input.v, lane, format.bits, format.one);
        write_compare_operand(input.v + 2, lane, format.bits, format.one);
      }
      write_compare_operand(input.v, 63, format.bits, format.quiet);
      for (uint64_t mode : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP)}) {
        uint64_t result = 0;
        uint32_t status = 0x100;
        ASSERT_EQ(format.call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                                  RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                              ~0ULL, mode, &result, input.v, input.v + 2, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(result, 1ULL << 63);
        EXPECT_EQ(status, 0x100U);
      }
    }
  }
}
} // namespace
