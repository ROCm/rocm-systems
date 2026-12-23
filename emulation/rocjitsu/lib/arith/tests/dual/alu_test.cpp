// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for VOPD arithmetic, selection, and move wrappers.

#include "dual/helpers.h"
#include "rj_arith/detail/rj_arith_dual.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_integer.h"
#include "rj_arith/detail/rj_arith_register.h"

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMulF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_mul_f32_w32,
                                    rj_internal_arith_v_mul_f32_w32_gfx10, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0x40c00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMulF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_mul_f32_w32_gfx12,
                                    rj_internal_arith_v_mul_f32_w32_gfx12, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0x40c00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualAddF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_add_f32_w32,
                                    rj_internal_arith_v_add_f32_w32_gfx10, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0x40a00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualAddF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_add_f32_w32_gfx12,
                                    rj_internal_arith_v_add_f32_w32_gfx12, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0x40a00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualSubF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_sub_f32_w32,
                                    rj_internal_arith_v_sub_f32_w32_gfx10, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0xbf800000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualSubF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_sub_f32_w32_gfx12,
                                    rj_internal_arith_v_sub_f32_w32_gfx12, 0x40000000U, 0x40400000U,
                                    0x40800000U, 0xbf800000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualSubrevF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_subrev_f32_w32,
                                    rj_internal_arith_v_subrev_f32_w32_gfx10, 0x40000000U,
                                    0x40400000U, 0x40800000U, 0x3f800000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualSubrevF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_subrev_f32_w32_gfx12,
                                    rj_internal_arith_v_subrev_f32_w32_gfx12, 0x40000000U,
                                    0x40400000U, 0x40800000U, 0x3f800000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMulDx9ZeroF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32,
                                    rj_internal_arith_v_mul_dx9_zero_f32_w32, 0x40000000U,
                                    0x40400000U, 0x40800000U, 0x40c00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMulDx9ZeroF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_dual(rj_internal_arith_v_dual_mul_dx9_zero_f32_w32_gfx12,
                                    rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx12, 0x40000000U,
                                    0x40400000U, 0x40800000U, 0x40c00000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMovB32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)b;
        (void)s;
        return rj_internal_arith_v_dual_mov_b32_w32(f, e, m, d, a);
      },
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)b;
        (void)s;
        return rj_internal_arith_v_mov_b32_w32(f, e, m, d, a);
      },
      0x40000000U, 0x40400000U, 0x40800000U, 0x40000000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualCndmaskB32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_dual_cndmask_b32_w32(f, e, m, d, a, b, 0xaaaaaaaaU);
      },
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_cndmask_b32_w32(f, e, m, d, a, b, 0xaaaaaaaaU);
      },
      0x40000000U, 0x40400000U, 0x40800000U, 0x40000000U, true);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMaxNumF32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      rj_internal_arith_v_dual_max_num_f32_w32,
      rocjitsu::arith::test::selection_reference<false>(rj_internal_arith_v_max_num_f32_w32),
      0x40000000U, 0x40400000U, 0x40800000U, 0x40400000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMinNumF32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      rj_internal_arith_v_dual_min_num_f32_w32,
      rocjitsu::arith::test::selection_reference<false>(rj_internal_arith_v_min_num_f32_w32),
      0x40000000U, 0x40400000U, 0x40800000U, 0x40000000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMaxF32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      rj_internal_arith_v_dual_max_f32_w32,
      rocjitsu::arith::test::selection_reference<true>(rj_internal_arith_v_max_f32_w32),
      0x40000000U, 0x40400000U, 0x40800000U, 0x40400000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualMinF32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      rj_internal_arith_v_dual_min_f32_w32,
      rocjitsu::arith::test::selection_reference<true>(rj_internal_arith_v_min_f32_w32),
      0x40000000U, 0x40400000U, 0x40800000U, 0x40000000U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualAddNcU32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_dual_add_nc_u32_w32(f, e, m, d, a, b);
      },
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_add_nc_u32_w32(f, e, m, d, a, b);
      },
      2U, 3U, 0x40800000U, 5U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualLshlrevB32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_dual_lshlrev_b32_w32(f, e, m, d, a, b);
      },
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_lshlrev_b32_w32(f, e, m, d, a, b);
      },
      2U, 3U, 0x40800000U, 12U, false);
}

// Check VOPD results and status against the corresponding ordinary instruction.
TEST(DualAndB32W32, Arithmetic) {
  rocjitsu::arith::test::check_dual(
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_dual_and_b32_w32(f, e, m, d, a, b);
      },
      [](auto f, auto e, auto m, auto d, auto a, auto b, auto s) {
        (void)s;
        return rj_internal_arith_v_and_b32_w32(f, e, m, d, a, b);
      },
      2U, 3U, 0x40800000U, 2U, false);
}
