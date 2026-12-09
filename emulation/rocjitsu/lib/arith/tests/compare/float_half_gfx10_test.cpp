// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compare/signaling_clamp_test.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

TEST(CompareCmpFF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32, true>(rj_arith_v_cmp_f_f16_w32_gfx10,
                                              rj_arith_v_cmp_f_f16_w32);
}

TEST(CompareCmpFF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64, true>(rj_arith_v_cmp_f_f16_w64_gfx10,
                                              rj_arith_v_cmp_f_f16_w64);
}

TEST(CompareCmpLtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_lt_f16_w32_gfx10, rj_arith_v_cmp_lt_f16_w32);
}

TEST(CompareCmpLtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_lt_f16_w64_gfx10, rj_arith_v_cmp_lt_f16_w64);
}

TEST(CompareCmpEqF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_eq_f16_w32_gfx10, rj_arith_v_cmp_eq_f16_w32);
}

TEST(CompareCmpEqF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_eq_f16_w64_gfx10, rj_arith_v_cmp_eq_f16_w64);
}

TEST(CompareCmpLeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_le_f16_w32_gfx10, rj_arith_v_cmp_le_f16_w32);
}

TEST(CompareCmpLeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_le_f16_w64_gfx10, rj_arith_v_cmp_le_f16_w64);
}

TEST(CompareCmpGtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_gt_f16_w32_gfx10, rj_arith_v_cmp_gt_f16_w32);
}

TEST(CompareCmpGtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_gt_f16_w64_gfx10, rj_arith_v_cmp_gt_f16_w64);
}

TEST(CompareCmpLgF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_lg_f16_w32_gfx10, rj_arith_v_cmp_lg_f16_w32);
}

TEST(CompareCmpLgF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_lg_f16_w64_gfx10, rj_arith_v_cmp_lg_f16_w64);
}

TEST(CompareCmpGeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_ge_f16_w32_gfx10, rj_arith_v_cmp_ge_f16_w32);
}

TEST(CompareCmpGeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_ge_f16_w64_gfx10, rj_arith_v_cmp_ge_f16_w64);
}

TEST(CompareCmpOF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_o_f16_w32_gfx10, rj_arith_v_cmp_o_f16_w32);
}

TEST(CompareCmpOF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_o_f16_w64_gfx10, rj_arith_v_cmp_o_f16_w64);
}

TEST(CompareCmpUF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_u_f16_w32_gfx10, rj_arith_v_cmp_u_f16_w32);
}

TEST(CompareCmpUF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_u_f16_w64_gfx10, rj_arith_v_cmp_u_f16_w64);
}

TEST(CompareCmpNgeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_nge_f16_w32_gfx10,
                                        rj_arith_v_cmp_nge_f16_w32);
}

TEST(CompareCmpNgeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_nge_f16_w64_gfx10,
                                        rj_arith_v_cmp_nge_f16_w64);
}

TEST(CompareCmpNlgF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_nlg_f16_w32_gfx10,
                                        rj_arith_v_cmp_nlg_f16_w32);
}

TEST(CompareCmpNlgF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_nlg_f16_w64_gfx10,
                                        rj_arith_v_cmp_nlg_f16_w64);
}

TEST(CompareCmpNgtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_ngt_f16_w32_gfx10,
                                        rj_arith_v_cmp_ngt_f16_w32);
}

TEST(CompareCmpNgtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_ngt_f16_w64_gfx10,
                                        rj_arith_v_cmp_ngt_f16_w64);
}

TEST(CompareCmpNleF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_nle_f16_w32_gfx10,
                                        rj_arith_v_cmp_nle_f16_w32);
}

TEST(CompareCmpNleF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_nle_f16_w64_gfx10,
                                        rj_arith_v_cmp_nle_f16_w64);
}

TEST(CompareCmpNeqF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_neq_f16_w32_gfx10,
                                        rj_arith_v_cmp_neq_f16_w32);
}

TEST(CompareCmpNeqF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_neq_f16_w64_gfx10,
                                        rj_arith_v_cmp_neq_f16_w64);
}

TEST(CompareCmpNltF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmp_nlt_f16_w32_gfx10,
                                        rj_arith_v_cmp_nlt_f16_w32);
}

TEST(CompareCmpNltF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmp_nlt_f16_w64_gfx10,
                                        rj_arith_v_cmp_nlt_f16_w64);
}

TEST(CompareCmpTF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32, true>(rj_arith_v_cmp_t_f16_w32_gfx10,
                                              rj_arith_v_cmp_t_f16_w32);
}

TEST(CompareCmpTF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64, true>(rj_arith_v_cmp_t_f16_w64_gfx10,
                                              rj_arith_v_cmp_t_f16_w64);
}

TEST(CompareCmpxFF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32, true>(rj_arith_v_cmpx_f_f16_w32_gfx10,
                                              rj_arith_v_cmpx_f_f16_w32);
}

TEST(CompareCmpxFF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64, true>(rj_arith_v_cmpx_f_f16_w64_gfx10,
                                              rj_arith_v_cmpx_f_f16_w64);
}

TEST(CompareCmpxLtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_lt_f16_w32_gfx10,
                                        rj_arith_v_cmpx_lt_f16_w32);
}

TEST(CompareCmpxLtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_lt_f16_w64_gfx10,
                                        rj_arith_v_cmpx_lt_f16_w64);
}

TEST(CompareCmpxEqF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_eq_f16_w32_gfx10,
                                        rj_arith_v_cmpx_eq_f16_w32);
}

TEST(CompareCmpxEqF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_eq_f16_w64_gfx10,
                                        rj_arith_v_cmpx_eq_f16_w64);
}

TEST(CompareCmpxLeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_le_f16_w32_gfx10,
                                        rj_arith_v_cmpx_le_f16_w32);
}

TEST(CompareCmpxLeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_le_f16_w64_gfx10,
                                        rj_arith_v_cmpx_le_f16_w64);
}

TEST(CompareCmpxGtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_gt_f16_w32_gfx10,
                                        rj_arith_v_cmpx_gt_f16_w32);
}

TEST(CompareCmpxGtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_gt_f16_w64_gfx10,
                                        rj_arith_v_cmpx_gt_f16_w64);
}

TEST(CompareCmpxLgF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_lg_f16_w32_gfx10,
                                        rj_arith_v_cmpx_lg_f16_w32);
}

TEST(CompareCmpxLgF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_lg_f16_w64_gfx10,
                                        rj_arith_v_cmpx_lg_f16_w64);
}

TEST(CompareCmpxGeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_ge_f16_w32_gfx10,
                                        rj_arith_v_cmpx_ge_f16_w32);
}

TEST(CompareCmpxGeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_ge_f16_w64_gfx10,
                                        rj_arith_v_cmpx_ge_f16_w64);
}

TEST(CompareCmpxOF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_o_f16_w32_gfx10, rj_arith_v_cmpx_o_f16_w32);
}

TEST(CompareCmpxOF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_o_f16_w64_gfx10, rj_arith_v_cmpx_o_f16_w64);
}

TEST(CompareCmpxUF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_u_f16_w32_gfx10, rj_arith_v_cmpx_u_f16_w32);
}

TEST(CompareCmpxUF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_u_f16_w64_gfx10, rj_arith_v_cmpx_u_f16_w64);
}

TEST(CompareCmpxNgeF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_nge_f16_w32_gfx10,
                                        rj_arith_v_cmpx_nge_f16_w32);
}

TEST(CompareCmpxNgeF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_nge_f16_w64_gfx10,
                                        rj_arith_v_cmpx_nge_f16_w64);
}

TEST(CompareCmpxNlgF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_nlg_f16_w32_gfx10,
                                        rj_arith_v_cmpx_nlg_f16_w32);
}

TEST(CompareCmpxNlgF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_nlg_f16_w64_gfx10,
                                        rj_arith_v_cmpx_nlg_f16_w64);
}

TEST(CompareCmpxNgtF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_ngt_f16_w32_gfx10,
                                        rj_arith_v_cmpx_ngt_f16_w32);
}

TEST(CompareCmpxNgtF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_ngt_f16_w64_gfx10,
                                        rj_arith_v_cmpx_ngt_f16_w64);
}

TEST(CompareCmpxNleF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_nle_f16_w32_gfx10,
                                        rj_arith_v_cmpx_nle_f16_w32);
}

TEST(CompareCmpxNleF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_nle_f16_w64_gfx10,
                                        rj_arith_v_cmpx_nle_f16_w64);
}

TEST(CompareCmpxNeqF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_neq_f16_w32_gfx10,
                                        rj_arith_v_cmpx_neq_f16_w32);
}

TEST(CompareCmpxNeqF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_neq_f16_w64_gfx10,
                                        rj_arith_v_cmpx_neq_f16_w64);
}

TEST(CompareCmpxNltF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32>(rj_arith_v_cmpx_nlt_f16_w32_gfx10,
                                        rj_arith_v_cmpx_nlt_f16_w32);
}

TEST(CompareCmpxNltF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64>(rj_arith_v_cmpx_nlt_f16_w64_gfx10,
                                        rj_arith_v_cmpx_nlt_f16_w64);
}

TEST(CompareCmpxTF16W32Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 32, true>(rj_arith_v_cmpx_t_f16_w32_gfx10,
                                              rj_arith_v_cmpx_t_f16_w32);
}

TEST(CompareCmpxTF16W64Gfx10, Arithmetic) {
  check_signaling_clamp_compare<16, 64, true>(rj_arith_v_cmpx_t_f16_w64_gfx10,
                                              rj_arith_v_cmpx_t_f16_w64);
}
} // namespace
