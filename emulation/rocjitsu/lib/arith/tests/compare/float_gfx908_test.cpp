// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Include constants and aliases.

#include "common/registers.h"
#include "compare/signaling_clamp_test.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

TEST(CompareCmpFF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_f_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_f_f16_w64);
}

TEST(CompareCmpLtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_lt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_lt_f16_w64);
}

TEST(CompareCmpEqF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_eq_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_eq_f16_w64);
}

TEST(CompareCmpLeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_le_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_le_f16_w64);
}

TEST(CompareCmpGtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_gt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_gt_f16_w64);
}

TEST(CompareCmpLgF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_lg_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_lg_f16_w64);
}

TEST(CompareCmpGeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_ge_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_ge_f16_w64);
}

TEST(CompareCmpOF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_o_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_o_f16_w64);
}

TEST(CompareCmpUF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_u_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_u_f16_w64);
}

TEST(CompareCmpNgeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_nge_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_nge_f16_w64);
}

TEST(CompareCmpNlgF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_nlg_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlg_f16_w64);
}

TEST(CompareCmpNgtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_ngt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_ngt_f16_w64);
}

TEST(CompareCmpNleF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_nle_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_nle_f16_w64);
}

TEST(CompareCmpNeqF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_neq_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_neq_f16_w64);
}

TEST(CompareCmpNltF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_nlt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlt_f16_w64);
}

TEST(CompareCmpTF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmp_t_f16_w64_gfx908,
                                        rj_internal_arith_v_cmp_t_f16_w64);
}

TEST(CompareCmpxFF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_f_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_f_f16_w64);
}

TEST(CompareCmpxLtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_lt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lt_f16_w64);
}

TEST(CompareCmpxEqF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_eq_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_eq_f16_w64);
}

TEST(CompareCmpxLeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_le_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_le_f16_w64);
}

TEST(CompareCmpxGtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_gt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_gt_f16_w64);
}

TEST(CompareCmpxLgF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_lg_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lg_f16_w64);
}

TEST(CompareCmpxGeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_ge_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ge_f16_w64);
}

TEST(CompareCmpxOF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_o_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_o_f16_w64);
}

TEST(CompareCmpxUF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_u_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_u_f16_w64);
}

TEST(CompareCmpxNgeF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_nge_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nge_f16_w64);
}

TEST(CompareCmpxNlgF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_nlg_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlg_f16_w64);
}

TEST(CompareCmpxNgtF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_ngt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ngt_f16_w64);
}

TEST(CompareCmpxNleF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_nle_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nle_f16_w64);
}

TEST(CompareCmpxNeqF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_neq_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_neq_f16_w64);
}

TEST(CompareCmpxNltF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_nlt_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlt_f16_w64);
}

TEST(CompareCmpxTF16W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_internal_arith_v_cmpx_t_f16_w64_gfx908,
                                        rj_internal_arith_v_cmpx_t_f16_w64);
}

TEST(CompareCmpFF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_f_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_f_f32_w64);
}

TEST(CompareCmpLtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_lt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_lt_f32_w64);
}

TEST(CompareCmpEqF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_eq_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_eq_f32_w64);
}

TEST(CompareCmpLeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_le_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_le_f32_w64);
}

TEST(CompareCmpGtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_gt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_gt_f32_w64);
}

TEST(CompareCmpLgF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_lg_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_lg_f32_w64);
}

TEST(CompareCmpGeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_ge_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_ge_f32_w64);
}

TEST(CompareCmpOF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_o_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_o_f32_w64);
}

TEST(CompareCmpUF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_u_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_u_f32_w64);
}

TEST(CompareCmpNgeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_nge_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_nge_f32_w64);
}

TEST(CompareCmpNlgF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_nlg_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlg_f32_w64);
}

TEST(CompareCmpNgtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_ngt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_ngt_f32_w64);
}

TEST(CompareCmpNleF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_nle_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_nle_f32_w64);
}

TEST(CompareCmpNeqF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_neq_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_neq_f32_w64);
}

TEST(CompareCmpNltF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_nlt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlt_f32_w64);
}

TEST(CompareCmpTF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmp_t_f32_w64_gfx908,
                                        rj_internal_arith_v_cmp_t_f32_w64);
}

TEST(CompareCmpxFF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_f_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_f_f32_w64);
}

TEST(CompareCmpxLtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_lt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lt_f32_w64);
}

TEST(CompareCmpxEqF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_eq_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_eq_f32_w64);
}

TEST(CompareCmpxLeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_le_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_le_f32_w64);
}

TEST(CompareCmpxGtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_gt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_gt_f32_w64);
}

TEST(CompareCmpxLgF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_lg_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lg_f32_w64);
}

TEST(CompareCmpxGeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_ge_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ge_f32_w64);
}

TEST(CompareCmpxOF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_o_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_o_f32_w64);
}

TEST(CompareCmpxUF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_u_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_u_f32_w64);
}

TEST(CompareCmpxNgeF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_nge_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nge_f32_w64);
}

TEST(CompareCmpxNlgF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_nlg_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlg_f32_w64);
}

TEST(CompareCmpxNgtF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_ngt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ngt_f32_w64);
}

TEST(CompareCmpxNleF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_nle_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nle_f32_w64);
}

TEST(CompareCmpxNeqF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_neq_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_neq_f32_w64);
}

TEST(CompareCmpxNltF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_nlt_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlt_f32_w64);
}

TEST(CompareCmpxTF32W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<32, 64>(rj_internal_arith_v_cmpx_t_f32_w64_gfx908,
                                        rj_internal_arith_v_cmpx_t_f32_w64);
}

TEST(CompareCmpFF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_f_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_f_f64_w64);
}

TEST(CompareCmpLtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_lt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_lt_f64_w64);
}

TEST(CompareCmpEqF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_eq_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_eq_f64_w64);
}

TEST(CompareCmpLeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_le_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_le_f64_w64);
}

TEST(CompareCmpGtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_gt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_gt_f64_w64);
}

TEST(CompareCmpLgF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_lg_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_lg_f64_w64);
}

TEST(CompareCmpGeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_ge_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_ge_f64_w64);
}

TEST(CompareCmpOF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_o_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_o_f64_w64);
}

TEST(CompareCmpUF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_u_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_u_f64_w64);
}

TEST(CompareCmpNgeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_nge_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_nge_f64_w64);
}

TEST(CompareCmpNlgF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_nlg_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlg_f64_w64);
}

TEST(CompareCmpNgtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_ngt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_ngt_f64_w64);
}

TEST(CompareCmpNleF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_nle_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_nle_f64_w64);
}

TEST(CompareCmpNeqF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_neq_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_neq_f64_w64);
}

TEST(CompareCmpNltF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_nlt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_nlt_f64_w64);
}

TEST(CompareCmpTF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmp_t_f64_w64_gfx908,
                                        rj_internal_arith_v_cmp_t_f64_w64);
}

TEST(CompareCmpxFF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_f_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_f_f64_w64);
}

TEST(CompareCmpxLtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_lt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lt_f64_w64);
}

TEST(CompareCmpxEqF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_eq_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_eq_f64_w64);
}

TEST(CompareCmpxLeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_le_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_le_f64_w64);
}

TEST(CompareCmpxGtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_gt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_gt_f64_w64);
}

TEST(CompareCmpxLgF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_lg_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_lg_f64_w64);
}

TEST(CompareCmpxGeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_ge_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ge_f64_w64);
}

TEST(CompareCmpxOF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_o_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_o_f64_w64);
}

TEST(CompareCmpxUF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_u_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_u_f64_w64);
}

TEST(CompareCmpxNgeF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_nge_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nge_f64_w64);
}

TEST(CompareCmpxNlgF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_nlg_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlg_f64_w64);
}

TEST(CompareCmpxNgtF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_ngt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_ngt_f64_w64);
}

TEST(CompareCmpxNleF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_nle_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nle_f64_w64);
}

TEST(CompareCmpxNeqF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_neq_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_neq_f64_w64);
}

TEST(CompareCmpxNltF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_nlt_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_nlt_f64_w64);
}

TEST(CompareCmpxTF64W64Gfx908, Arithmetic) {
  check_signaling_clamp_compare<64, 64>(rj_internal_arith_v_cmpx_t_f64_w64_gfx908,
                                        rj_internal_arith_v_cmpx_t_f64_w64);
}

// Classification and predicate evaluation precede an aliased status store.
} // namespace
