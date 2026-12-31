// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for fused multiply-accumulate into D.

#include "fp/fma_reference.h"
#include "fp/fma_test.h"
#include "fp/half_fma_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {

// FP exception contributions from the inherited rocjitsu model and the
// old suite's gfx1201-validated cases. Test each cause alone, then accumulated;
// an inactive exceptional lane must not contribute. No host flags are read.
using rocjitsu::arith::test::StatusCase;

const StatusCase status_cases_f16[] = {
    {0x3c00U, 0x3c00U, 0x0U, 0},
    {0x0U, 0x7c00U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x7bffU, 0x4000U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3c01U, 0x3c01U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x1U, 0x3800U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
         RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
};

} // namespace

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmacF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<32, /*Packed=*/false, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f16_w32_gfx12,
      /*gfx12=*/true, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmacF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<32, /*Packed=*/false, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f16_w32, /*gfx12=*/false, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmacF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<64, /*Packed=*/false, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f16_w64_gfx12,
      /*gfx12=*/true, status_cases_f16);
}

// Check FP16 fused arithmetic, halfword selection, aliases, and FP-status cases.
TEST(FpFmacF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_half_fma<64, /*Packed=*/false, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f16_w64, /*gfx12=*/false, status_cases_f16);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmacF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 32, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f32_w32_gfx12,
      /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmacF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 32, /*Accumulate=*/true>(rj_internal_arith_v_fmac_f32_w32,
                                                                /*gfx12=*/false);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmacF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 64, /*Accumulate=*/true>(
      rj_internal_arith_v_fmac_f32_w64_gfx12,
      /*gfx12=*/true);
}

// Check fused arithmetic, modifiers, aliases, and supported FP-status behavior.
TEST(FpFmacF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_fma<32, 64, /*Accumulate=*/true>(rj_internal_arith_v_fmac_f32_w64,
                                                                /*gfx12=*/false);
}
