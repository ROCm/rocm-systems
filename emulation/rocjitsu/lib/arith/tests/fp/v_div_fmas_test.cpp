// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for conditionally scaled division FMA and FP-status expectations.

#include "common/registers.h"
#include "fp/div_fmas_test.h"
#include "fp/div_omod_gfx11_test.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

namespace {
// Literal exception contributions from the inherited rocjitsu model and the
// old suite's gfx1201-validated cases. Test each cause alone, then accumulated;
// an inactive exceptional lane must not contribute. No host flags are read.
struct StatusCase {
  uint64_t a, b, c;
  uint32_t causes;
};

const StatusCase status_cases_f32[] = {
    {0x3f800000U, 0x3f800000U, 0x0U, 0},
    {0x0U, 0x7f800000U, 0x0U, 0},
    {0x7f7fffffU, 0x40000000U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3f800001U, 0x3f800001U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x1U, 0x3f000000U, 0x0U,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    // The inherited classifier tests tininess at normal precision, before
    // limiting the exponent. Rounding up to minimum normal only at subnormal
    // precision still reports UNDERFLOW; the closer product below does not.
    {0x00800000U, 0x3f7fffffU, 0,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x00800001U, 0x3f7ffffeU, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x00800000U, 0x3f7fffffU, 0x80000001U,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x00800000U, 0x3f7ffffeU, 0, 0},
};

const StatusCase status_cases_f64[] = {
    {0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x0ULL, 0},
    {0x0ULL, 0x7ff0000000000000ULL, 0x0ULL, 0},
    {0x7fefffffffffffffULL, 0x4000000000000000ULL, 0x0ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3ff0000000000001ULL, 0x3ff0000000000001ULL, 0x0ULL, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x1ULL, 0x3fe0000000000000ULL, 0x0ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x0010000000000000ULL, 0x3fefffffffffffffULL, 0,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x0010000000000001ULL, 0x3feffffffffffffeULL, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x0010000000000000ULL, 0x3fefffffffffffffULL, 0x8000000000000001ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x0010000000000000ULL, 0x3feffffffffffffeULL, 0, 0},
};
} // namespace

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<32, 32>(rj_internal_arith_v_div_fmas_f32_w32_gfx12,
                                                /*gfx12=*/true, status_cases_f32);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<32, 32>(rj_internal_arith_v_div_fmas_f32_w32,
                                                /*gfx12=*/false, status_cases_f32);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<32, 64>(rj_internal_arith_v_div_fmas_f32_w64_gfx12,
                                                /*gfx12=*/true, status_cases_f32);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<32, 64>(rj_internal_arith_v_div_fmas_f32_w64,
                                                /*gfx12=*/false, status_cases_f32);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<64, 32>(rj_internal_arith_v_div_fmas_f64_w32_gfx12,
                                                /*gfx12=*/true, status_cases_f64);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<64, 32>(rj_internal_arith_v_div_fmas_f64_w32,
                                                /*gfx12=*/false, status_cases_f64);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<64, 64>(rj_internal_arith_v_div_fmas_f64_w64_gfx12,
                                                /*gfx12=*/true, status_cases_f64);
}

// Check division FMA results, conditional scaling, and supported FP status.
TEST(FpDivFmasF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fmas<64, 64>(rj_internal_arith_v_div_fmas_f64_w64,
                                                /*gfx12=*/false, status_cases_f64);
}

// gfx1100/W7900 captures supplied in PR #13952: selected sNaNs quiet only
// with IEEE set (VCC=0).
template <int Width, int Lanes, typename Call> static void check_rdna3_nan(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr uint64_t one = Width == 32 ? 0x3f800000ULL : 0x3ff0000000000000ULL;
  constexpr uint64_t snan = Width == 32 ? 0x7f800001ULL : 0x7ff0000000000001ULL;
  constexpr uint64_t quiet = Width == 32 ? 0x00400000ULL : 0x0008000000000000ULL;
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        for (int operand : {0, 1, 2}) {
          Registers<8, Lanes> r;
          for (int i = 0; i < 3; ++i) {
            write_fp(r.v + 2 * i, Lanes - 1, Width, i == operand ? snan : one);
          }
          uint32_t status = 0x80000000U;
          ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ieee,
                         Mask(1) << (Lanes - 1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                         r.template operand < Width == 64 ? 2 : 1 > (0),
                         r.template operand < Width == 64 ? 2 : 1 > (2),
                         r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x80000000U);
          EXPECT_EQ(read_fp(r.v + 6, Lanes - 1, Width), snan | (ieee ? quiet : 0));
        }
      }
    }
  }
}

TEST(FpDivFmasGfx11, SignalingNan) {
  check_rdna3_nan<32, 32>(rj_internal_arith_v_div_fmas_f32_w32);
  check_rdna3_nan<32, 64>(rj_internal_arith_v_div_fmas_f32_w64);
  check_rdna3_nan<64, 32>(rj_internal_arith_v_div_fmas_f64_w32);
  check_rdna3_nan<64, 64>(rj_internal_arith_v_div_fmas_f64_w64);
}

template <int Width, int Lanes, typename Call, typename Cases>
static void check_gfx950_div_fmas_mode3(Call call, const Cases &cases) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &test : cases) {
      for (bool dx10_off : {false, true}) {
        for (uint32_t init_status : {0U, 0x80000040U}) {
          Registers<8, Lanes> r;
          const int lane = Lanes - 1;
          write_fp(r.v, lane, Width, test.a);
          write_fp(r.v + 2, lane, Width, test.b);
          write_fp(r.v + 4, lane, Width, test.c);
          uint32_t status = init_status;
          const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                                 RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                 (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
          ASSERT_EQ(call(flags, Mask(1) << lane, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                         r.template operand < Width == 64 ? 2 : 1 > (0),
                         r.template operand < Width == 64 ? 2 : 1 > (2),
                         r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, init_status | (dx10_off ? test.causes : 0U));
        }
      }
    }
    // MI350X Wave 3A: DIV_FMAS only latches OVERFLOW/UNDERFLOW/INEXACT (union_ts=0x38), leaving
    // status==0 on IEEE=0 preserved sNaN; RTZ overflows to max-finite with OVERFLOW|INEXACT.
    constexpr uint64_t one = Width == 32 ? 0x3f800000ULL : 0x3ff0000000000000ULL;
    constexpr uint64_t snan = Width == 32 ? 0x7f800001ULL : 0x7ff0000000000001ULL;
    constexpr uint64_t max_fin = Width == 32 ? 0x7f7fffffULL : 0x7fefffffffffffffULL;
    constexpr uint64_t inf = max_fin + 1;
    constexpr uint64_t two = Width == 32 ? 0x40000000ULL : 0x4000000000000000ULL;
    Registers<8, Lanes> r;
    write_fp(r.v, 0, Width, snan);
    write_fp(r.v + 2, 0, Width, one);
    write_fp(r.v + 4, 0, Width, 0);
    uint32_t status = 0;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                       RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                   Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, 0, Width), snan);
    EXPECT_EQ(status, 0U);

    write_fp(r.v, 0, Width, max_fin);
    write_fp(r.v + 2, 0, Width, two);
    status = 0;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                       RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_ROUND_ZERO,
                   Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, 0, Width), max_fin);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);

    // Active-lane VCC scaling: 2^-86 (F32) / 2^-947 (F64) returns C without causes when VCC is
    // clear, and scales by 2^-64 / 2^-128 to +0 with UNDERFLOW|INEXACT when VCC is set.
    constexpr uint64_t scaled_half_ulp = Width == 32 ? 0x14800000ULL : 0x04c0000000000000ULL;
    const int last = Lanes - 1;
    const Mask active = Mask(1) << last;
    write_fp(r.v, last, Width, 0);
    write_fp(r.v + 2, last, Width, 0);
    write_fp(r.v + 4, last, Width, scaled_half_ulp);
    const uint64_t rne_mode3 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                               RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    status = 0;
    ASSERT_EQ(call(rne_mode3, active, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), scaled_half_ulp);
    EXPECT_EQ(status, 0U);
    status = 0;
    ASSERT_EQ(call(rne_mode3, active, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), active, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), 0U);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);

    // MI350X RTZ tininess boundary (div_cvt_micro.bin idx=0/1): a product in
    // (min_normal - 0.5 ulp, min_normal) rounds up to min_normal with INEXACT (0x20) in RNE, but
    // truncates to max_subnormal with UNDERFLOW|INEXACT (0x30) in RTZ (MODE=0x2ff).
    constexpr uint64_t sign_bit = Width == 32 ? 0x80000000ULL : 0x8000000000000000ULL;
    constexpr uint64_t near_a = Width == 32 ? 0x00800001ULL : 0x0010000000000001ULL;
    constexpr uint64_t near_b = Width == 32 ? 0x3f7ffffeULL : 0x3feffffffffffffeULL;
    constexpr uint64_t min_norm = Width == 32 ? 0x00800000ULL : 0x0010000000000000ULL;
    constexpr uint64_t max_sub = min_norm - 1;
    for (uint64_t s : {uint64_t(0), sign_bit}) {
      write_fp(r.v, last, Width, near_a | s);
      write_fp(r.v + 2, last, Width, near_b);
      write_fp(r.v + 4, last, Width, 0);
      status = 0;
      ASSERT_EQ(call(rne_mode3, active, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, last, Width), min_norm | s);
      EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
      status = 0;
      ASSERT_EQ(call(rne_mode3 | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, active, 0,
                     r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, last, Width), max_sub | s);
      EXPECT_EQ(status,
                RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);

      // Directed rounding (RUP/RDN) at the smallest-normal boundary: outward rounding promotes to
      // min_normal with INEXACT (0x20), while inward rounding truncates to max_subnormal with
      // UNDERFLOW|INEXACT (0x30).
      for (uint64_t rnd : {RJ_INTERNAL_ARITH_FP_ROUND_UP, RJ_INTERNAL_ARITH_FP_ROUND_DOWN}) {
        const bool outward = (s == 0) ? (rnd == RJ_INTERNAL_ARITH_FP_ROUND_UP)
                                      : (rnd == RJ_INTERNAL_ARITH_FP_ROUND_DOWN);
        status = 0;
        ASSERT_EQ(call(rne_mode3 | rnd, active, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, last, Width), (outward ? min_norm : max_sub) | s);
        EXPECT_EQ(status, outward ? RJ_INTERNAL_ARITH_EXCEPTION_INEXACT
                                  : (RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
                                     RJ_INTERNAL_ARITH_EXCEPTION_INEXACT));
      }
    }

    constexpr int kRegs = Width == 64 ? 2 : 1;
    const auto invoke = [&](uint64_t fl, Mask mask, uint64_t mod, Mask vcc, uint32_t *st) {
      return call(fl, mask, mod, r.template operand<kRegs>(6), r.template operand<kRegs>(0),
                  r.template operand<kRegs>(2), r.template operand<kRegs>(4), vcc, st);
    };

    // Input/output denormal modes (div_cvt_micro.bin + Wave 5): FLUSH_INPUT_DENORMALS is ignored
    // without raising INPUT_DENORM on an exact subnormal product, whereas FLUSH_OUTPUT_DENORMALS
    // flushes an exact subnormal result to signed zero and latches UNDERFLOW|INEXACT (0x30).
    constexpr uint64_t half_min = Width == 32 ? 0x00400000ULL : 0x0008000000000000ULL;
    write_fp(r.v, last, Width, half_min | sign_bit);
    write_fp(r.v + 2, last, Width, one);
    write_fp(r.v + 4, last, Width, 0);
    status = 0;
    ASSERT_EQ(
        invoke(rne_mode3 | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, active, 0, Mask(0), &status),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), half_min | sign_bit);
    EXPECT_EQ(status, 0U);
    status = 0;
    ASSERT_EQ(invoke(rne_mode3 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, active, 0, Mask(0),
                     &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), sign_bit);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);

    // VCC=0 CLAMP and inactive/active OMOD_2 suppress TRAPSTS in mode 3 (and active OMOD_2 scales
    // across modes 1-3 under RNE and input-flushed RTZ while preserving IEEE=0 sNaNs).
    write_fp(r.v, last, Width, max_fin);
    write_fp(r.v + 2, last, Width, two);
    write_fp(r.v + 4, last, Width, 0);
    status = 0x40U;
    ASSERT_EQ(invoke(rne_mode3, active, RJ_INTERNAL_ARITH_ALU_CLAMP, Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), one);
    EXPECT_EQ(status, 0x40U);

    // Inactive OMOD_2 (IEEE=1, VCC=0, DX10_CLAMP=0) overflows max_finite * 2 + 0 to Inf like plain
    // FMAS, but suppresses the OVERFLOW|INEXACT (0x28) TRAPSTS update that plain FMAS latches.
    write_fp(r.v, last, Width, max_fin);
    write_fp(r.v + 2, last, Width, two);
    status = 0x40U;
    ASSERT_EQ(invoke(rne_mode3, active, 0, Mask(0), &status), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), inf);
    EXPECT_EQ(status, 0x68U);

    status = 0x40U;
    ASSERT_EQ(invoke(rne_mode3, active, RJ_INTERNAL_ARITH_ALU_OMOD_2, Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), inf);
    EXPECT_EQ(status, 0x40U);

    // Active OMOD_2 (IEEE=0, FLUSH_OUTPUT_DENORMALS=1): 1 * 1 + 0 scales to 2 under both RNE and
    // input-flushed RTZ in modes 1-3, while max_finite * 1 + 0 honors RTZ overflow to max_finite.
    for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (uint64_t active_round : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                     RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
        write_fp(r.v, last, Width, one);
        write_fp(r.v + 2, last, Width, one);
        status = 0x40U;
        ASSERT_EQ(invoke(cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | active_round,
                         active, RJ_INTERNAL_ARITH_ALU_OMOD_2, Mask(0), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, last, Width), two);
        EXPECT_EQ(status, 0x40U);
      }

      write_fp(r.v, last, Width, max_fin);
      write_fp(r.v + 2, last, Width, one);
      status = 0x40U;
      ASSERT_EQ(invoke(cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                           RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP_ROUND_ZERO,
                       active, RJ_INTERNAL_ARITH_ALU_OMOD_2, Mask(0), &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, last, Width), max_fin);
      EXPECT_EQ(status, 0x40U);
    }
    write_fp(r.v, last, Width, snan);
    status = 0x40U;
    ASSERT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                     active, RJ_INTERNAL_ARITH_ALU_OMOD_2, Mask(0), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, last, Width), snan);
    EXPECT_EQ(status, 0x40U);
  }
}

TEST(FpDivFmasGfx950, SignalingNanAndGuards) {
  check_rdna3_nan<32, 32>(rj_internal_arith_v_div_fmas_f32_w32_gfx950);
  check_rdna3_nan<32, 64>(rj_internal_arith_v_div_fmas_f32_w64_gfx950);
  check_rdna3_nan<64, 32>(rj_internal_arith_v_div_fmas_f64_w32_gfx950);
  check_rdna3_nan<64, 64>(rj_internal_arith_v_div_fmas_f64_w64_gfx950);
  check_gfx950_div_fmas_mode3<32, 32>(rj_internal_arith_v_div_fmas_f32_w32_gfx950,
                                      status_cases_f32);
  check_gfx950_div_fmas_mode3<32, 64>(rj_internal_arith_v_div_fmas_f32_w64_gfx950,
                                      status_cases_f32);
  check_gfx950_div_fmas_mode3<64, 32>(rj_internal_arith_v_div_fmas_f64_w32_gfx950,
                                      status_cases_f64);
  check_gfx950_div_fmas_mode3<64, 64>(rj_internal_arith_v_div_fmas_f64_w64_gfx950,
                                      status_cases_f64);
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    Registers<8, 32> r;
    write_fp(r.v, 0, 32, 0x3f800000U);
    write_fp(r.v + 2, 0, 32, 0x3f800000U);
    write_fp(r.v + 4, 0, 32, 0U);
    r.v[6][0] = 0xdeadbeefU;
    uint32_t status = 0xa5U;
    for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (uint64_t bad_omod :
           {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
        EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                      cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1U, bad_omod, r.v[6],
                      r.v[0], r.v[2], r.v[4], 0U, &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      }
      EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                    cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                        RJ_INTERNAL_ARITH_FP_ROUND_UP,
                    1U, RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[6], r.v[0], r.v[2], r.v[4], 0U, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                    cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1U,
                    RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[6], r.v[0], r.v[2], r.v[4], 1U, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    }
    for (uint64_t bad_mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF),
          uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
      EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                        RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                    1U, bad_mod, r.v[6], r.v[0], r.v[2], r.v[4], 0U, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
    for (uint64_t vcc1_mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
      EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                        RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                    1U, vcc1_mod, r.v[6], r.v[0], r.v[2], r.v[4], 1U, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
    EXPECT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                  1U, 0, r.v[6], r.v[0], r.v[2], r.v[4], 0U, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(r.v[6][0], 0xdeadbeefU);
    EXPECT_EQ(status, 0xa5U);
    // DX10_CLAMP=1 (default without DX10_CLAMP_OFF) suppresses TRAPSTS and permits null trapsts.
    ASSERT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1U, 0, r.v[6],
                  r.v[0], r.v[2], r.v[4], 0U, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[6][0], 0x3f800000U);
  }
}

namespace {
// Smallest-normal boundary captures with VCC clear. Tininess is judged after rounding at normal
// precision: a value that reaches the smallest normal only on the subnormal grid still flushes
// when MODE flushes outputs. C is the negative subnormal next to the smallest normal; the negative
// product is 1.25 or 1.75 normal-precision ulps there, or far below one under round-down.
struct TinyCase {
  uint64_t a, b, c, flags, expected;
  // VCC set: the result is scaled before rounding, by 2^64 (F32) when C's encoded exponent
  // exceeds its bias and by 2^-64 otherwise. Every case here has C below two, so all scale down.
  bool post_scale = false;
};

constexpr uint64_t flush =
    RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;

const TinyCase tiny_cases_f32[] = {
    {0x9a200000U, 0x1a000000U, 0x807fffffU, flush, 0x80000000U},
    {0x9a200000U, 0x1a000000U, 0x807fffffU, 0, 0x80800000U},
    {0x9a200000U, 0x1a000000U, 0x807fffffU, flush | RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x80800000U},
    {0x9a600000U, 0x1a000000U, 0x807fffffU, flush, 0x80800000U},
    {0x807fffffU, 0x00000001U, 0x807fffffU, flush, 0x80000000U},
    {0x807fffffU, 0x00000001U, 0x807fffffU, 0, 0x807fffffU},
    {0x807fffffU, 0x00000001U, 0x807fffffU, flush | RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x80000000U},
    {0x807fffffU, 0x00000001U, 0x807fffffU, RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x80800000U},
    // 2^-62 * (1 - 2^-24) scaled to 2^-126 - 2^-150: a tie that rounds up only on the subnormal
    // grid.
    {0x20800000U, 0x3f7fffffU, 0, flush, 0, true},
    {0x20800000U, 0x3f7fffffU, 0, 0, 0x00800000U, true},
};

const TinyCase tiny_cases_f64[] = {
    {0x9e54000000000000ULL, 0x1e60000000000000ULL, 0x800fffffffffffffULL, flush,
     0x8000000000000000ULL},
    {0x9e54000000000000ULL, 0x1e60000000000000ULL, 0x800fffffffffffffULL, 0, 0x8010000000000000ULL},
    {0x9e54000000000000ULL, 0x1e60000000000000ULL, 0x800fffffffffffffULL,
     flush | RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x8010000000000000ULL},
    {0x9e5c000000000000ULL, 0x1e60000000000000ULL, 0x800fffffffffffffULL, flush,
     0x8010000000000000ULL},
    {0x800fffffffffffffULL, 0x0010000000000000ULL, 0x800fffffffffffffULL, flush,
     0x8000000000000000ULL},
    {0x800fffffffffffffULL, 0x0010000000000000ULL, 0x800fffffffffffffULL, 0, 0x800fffffffffffffULL},
    {0x800fffffffffffffULL, 0x0010000000000000ULL, 0x800fffffffffffffULL,
     flush | RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x8000000000000000ULL},
    {0x800fffffffffffffULL, 0x0010000000000000ULL, 0x800fffffffffffffULL,
     RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x8010000000000000ULL},
};

template <int Width, int Lanes, typename Call, typename Cases>
void check_tiny(Call call, const Cases &cases) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &sample : cases) {
      SCOPED_TRACE(::testing::Message()
                   << std::hex << cpu << '/' << sample.a << '/' << sample.flags);
      Registers<8, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        write_fp(r.v, lane, Width, sample.a);
        write_fp(r.v + 2, lane, Width, sample.b);
        write_fp(r.v + 4, lane, Width, sample.c);
      }
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | sample.flags,
                     ~Mask(0), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4),
                     sample.post_scale ? ~Mask(0) : Mask(0), nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        EXPECT_EQ(read_fp(r.v + 6, lane, Width), sample.expected) << lane;
      }
    }
  }
}
} // namespace

// gfx1201 and gfx1100 give these results for both RDNA3 and gfx12 entry points.
TEST(FpDivFmas, TininessAfterRounding) {
  check_tiny<32, 32>(rj_internal_arith_v_div_fmas_f32_w32_gfx12, tiny_cases_f32);
  check_tiny<32, 64>(rj_internal_arith_v_div_fmas_f32_w64_gfx12, tiny_cases_f32);
  check_tiny<64, 32>(rj_internal_arith_v_div_fmas_f64_w32_gfx12, tiny_cases_f64);
  check_tiny<64, 64>(rj_internal_arith_v_div_fmas_f64_w64_gfx12, tiny_cases_f64);
  check_tiny<32, 32>(rj_internal_arith_v_div_fmas_f32_w32, tiny_cases_f32);
  check_tiny<32, 64>(rj_internal_arith_v_div_fmas_f32_w64, tiny_cases_f32);
  check_tiny<64, 32>(rj_internal_arith_v_div_fmas_f64_w32, tiny_cases_f64);
  check_tiny<64, 64>(rj_internal_arith_v_div_fmas_f64_w64, tiny_cases_f64);
}

// Compare backend policies on deterministic full-range operands and inherited gradual rounding.
template <int Width, int Lanes, bool Older, typename Call> static void check_cdna_fmas(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  const auto input = make_fp_inputs<Width, Lanes>();
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int sample = 0; sample < 64; ++sample) {
      constexpr uint64_t semantics[] = {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT};
      uint64_t flags = semantics[sample % std::size(semantics)] | (uint64_t(sample & 3) << 24) |
                       (sample & 4 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                       (sample & 8 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                       (sample & 16 ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
      if (Older && (sample & 32)) {
        flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
      }
      const uint64_t mode =
          uint64_t((sample >> 2) & 3) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
          (sample & 32 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0) |
          (sample & 16 ? RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_C : 0);
      const Mask exec_mask = Mask(0xaaaaaaaaaaaaaaaaULL) | 1;
      const Mask condition = Mask(0xccccccccccccccccULL);
      const int destination = sample & 1 ? 0 : 6;
      auto expected = input, actual = input;
      uint32_t status = 0x55;
      ASSERT_EQ(call(flags, exec_mask, mode,
                     expected.template operand < Width == 64 ? 2 : 1 > (destination),
                     expected.template operand < Width == 64 ? 2 : 1 > (0),
                     expected.template operand < Width == 64 ? 2 : 1 > (2),
                     expected.template operand < Width == 64 ? 2 : 1 > (4), condition, nullptr),
                0);
      ASSERT_EQ(call(flags | cpu, exec_mask, mode,
                     actual.template operand < Width == 64 ? 2 : 1 > (destination),
                     actual.template operand < Width == 64 ? 2 : 1 > (0),
                     actual.template operand < Width == 64 ? 2 : 1 > (2),
                     actual.template operand < Width == 64 ? 2 : 1 > (4), condition, &status),
                0);
      EXPECT_EQ(status, 0x55U);
      actual.expect_preserved(input, destination, Width / 32);
      for (int reg = 0; reg < Width / 32; ++reg) {
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(actual.v[destination + reg][lane], expected.v[destination + reg][lane]);
        }
      }
    }
    // Cancellation and overflow expose the directed-rounding choices independently
    // of the pseudorandom scalar/SIMD comparisons above.
    constexpr uint64_t sign = 1ULL << (Width - 1);
    constexpr uint64_t one = Width == 32 ? 0x3f800000ULL : 0x3ff0000000000000ULL;
    constexpr uint64_t infinity = Width == 32 ? 0x7f800000ULL : 0x7ff0000000000000ULL;
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      for (int scenario = 0; scenario < 3; ++scenario) {
        Registers<8, Lanes> boundary;
        const uint64_t mode = scenario == 2 ? RJ_INTERNAL_ARITH_ALU_OMOD_2 : 0;
        for (int lane = 0; lane < Lanes; ++lane) {
          const uint64_t negative = lane & 1 ? sign : 0;
          write_fp(boundary.v, lane, Width, (scenario ? infinity - 1 : one) | negative);
          write_fp(boundary.v + 2, lane, Width,
                   scenario == 1 ? one + (1ULL << (Width == 32 ? 23 : 52)) : one);
          write_fp(boundary.v + 4, lane, Width, scenario ? negative : one | (negative ^ sign));
        }
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | (uint64_t(rounding) << 24),
                       Mask(~Mask(0)), mode, boundary.template operand < Width == 64 ? 2 : 1 > (6),
                       boundary.template operand < Width == 64 ? 2 : 1 > (0),
                       boundary.template operand < Width == 64 ? 2 : 1 > (2),
                       boundary.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), nullptr),
                  0);
        for (int lane = 0; lane < Lanes; ++lane) {
          const uint64_t negative = lane & 1 ? sign : 0;
          const bool to_infinity = rounding == 0 || rounding == (negative ? 2U : 1U);
          const uint64_t expected = scenario ? negative | (to_infinity ? infinity : infinity - 1)
                                    : rounding == 2 ? sign
                                                    : 0;
          EXPECT_EQ(read_fp(boundary.v + 6, lane, Width), expected);
        }
      }
    }
    // Half a minimum subnormal plus maximum subnormal rounds to minimum normal
    // before OMOD. Rounding at normal precision and flushing first would return zero.
    Registers<8, Lanes> boundary;
    constexpr uint64_t hidden = 1ULL << (Width == 32 ? 23 : 52);
    constexpr uint64_t half = Width == 32 ? 0x3f000000ULL : 0x3fe0000000000000ULL;
    write_fp(boundary.v, 0, Width, half);
    write_fp(boundary.v + 2, 0, Width, 1);
    write_fp(boundary.v + 4, 0, Width, hidden - 1);
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                   Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2,
                   boundary.template operand < Width == 64 ? 2 : 1 > (6),
                   boundary.template operand < Width == 64 ? 2 : 1 > (0),
                   boundary.template operand < Width == 64 ? 2 : 1 > (2),
                   boundary.template operand < Width == 64 ? 2 : 1 > (4), Mask(0), nullptr),
              0);
    EXPECT_EQ(read_fp(boundary.v + 6, 0, Width), 2 * hidden);
  }
  EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(0), 0, nullptr,
                 nullptr, nullptr, nullptr, Mask(0), nullptr),
            RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
}

TEST(CdnaDivFmas, Arithmetic) {
  check_cdna_fmas<32, 32, true>(rj_internal_arith_v_div_fmas_f32_w32_gfx942);
  check_cdna_fmas<32, 64, true>(rj_internal_arith_v_div_fmas_f32_w64_gfx942);
  check_cdna_fmas<64, 32, true>(rj_internal_arith_v_div_fmas_f64_w32_gfx942);
  check_cdna_fmas<64, 64, true>(rj_internal_arith_v_div_fmas_f64_w64_gfx942);
  check_cdna_fmas<32, 32, false>(rj_internal_arith_v_div_fmas_f32_w32_gfx1250);
  check_cdna_fmas<64, 32, false>(rj_internal_arith_v_div_fmas_f64_w32_gfx1250);
}

namespace {
using rocjitsu::arith::test::DivOmodGfx11;

// W7900 (gfx1100, ROCm 7.2) wave32 lanes captured on 2026-11-18 with the omod3 probe: the hardware
// MODE word is written per lane (rounding, denormals, DX10_CLAMP, IEEE), VCC is set per wave.
// OMOD is active only with output denormals flushed and IEEE clear; the result rounds at normal
// precision, is scaled, and overflows per the guest rounding: infinity for nearest and the
// rounding toward the sign, max-finite otherwise. A denormal result becomes +0 before the scale,
// while the smallest normal halved keeps its sign. Signaling NaNs pass through; CLAMP applies last.
//
// The rows above the separator all hold an operand outside the exact AVX-512 backend's admitted
// exponent range, so they exercise the scalar model. The rows below it keep every operand inside
// that range, so with VCC clear they reach the backend this change newly selects: a product that
// rounds differently under each guest mode, the same product scaled up and down, an output
// modifier dropped because output denormals are preserved, and the zero-sign rule that makes an
// exact -0 come back as +0 once a modifier scales it.
const DivOmodGfx11 omod_lanes_f32[] = {
    {"mul2 overflow nearest", 0x100, 0x7f000000, 0x3f800000, 0, 0x7f800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round up", 0x101, 0x7f000000, 0x3f800000, 0, 0x7f800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round down", 0x102, 0x7f000000, 0x3f800000, 0, 0x7f7fffff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow toward zero", 0x103, 0x7f000000, 0x3f800000, 0, 0x7f7fffff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 with input denormals allowed", 0x110, 0x7f000000, 0x3f800000, 0, 0x7f800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with output denormals", 0x130, 0x7f000000, 0x3f800000, 0, 0x7f000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with IEEE", 0x300, 0x7f000000, 0x3f800000, 0, 0x7f000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul4 overflow nearest", 0x100, 0x7e800000, 0x3f800000, 0, 0x7f800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"mul4 overflow round down", 0x102, 0x7e800000, 0x3f800000, 0, 0x7f7fffff,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"div2 flushes the smallest normal", 0x100, 0x00800000, 0x3f800000, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"div2 keeps the flushed sign", 0x100, 0x80800000, 0x3f800000, 0, 0x80000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"mul2 of a tiny negative product is +0", 0x110, 0x80000001, 0x3f800000, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 round-down carry reaches the smallest normal", 0x102, 0x9a200000, 0x1a000000, 0x807fffff,
     0x81000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 nearest flushes the same product", 0x100, 0x9a200000, 0x1a000000, 0x807fffff, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 toward zero flushes the same product", 0x103, 0x9a200000, 0x1a000000, 0x807fffff,
     0x00000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    // 2^-126 * (1 - 2^-24) is exact at normal precision and below the smallest normal, so OMOD
    // gives +0; rounding on the subnormal grid would reach the smallest normal and double it.
    {"mul2 of a tie below the smallest normal rounds at normal precision", 0x100, 0x00800000,
     0x3f7fffff, 0, 0x00000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the same tie round up", 0x101, 0x00800000, 0x3f7fffff, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the same tie after VCC scaling", 0x100, 0x20800000, 0x3f7fffff, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2, true},
    {"mul2 keeps a signaling NaN", 0x100, 0x7f800001, 0x3f800000, 0, 0x7f800001,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 after VCC scaling overflows nearest", 0x100, 0x7f000000, 0x3f800000, 0x40000000,
     0x7f800000, RJ_INTERNAL_ARITH_ALU_OMOD_2, true},
    {"mul2 after VCC scaling overflows toward zero", 0x103, 0x7f000000, 0x3f800000, 0x40000000,
     0x7f7fffff, RJ_INTERNAL_ARITH_ALU_OMOD_2, true},
    {"mul2 clamp after overflow", 0x100, 0x7f000000, 0x3f800000, 0, 0x3f800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp of a negative overflow", 0x100, 0xff000000, 0x3f800000, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp of a NaN with DX10_CLAMP", 0x100, 0x7f800001, 0x3f800000, 0, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp keeps a NaN without DX10_CLAMP", 0x000, 0x7f800001, 0x3f800000, 0, 0x7f800001,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},

    // Operands inside the exact backend's admitted exponent range; VCC is clear in all of them.
    {"mul2 round down", 0x102, 0x436a3cd0, 0xb75bb10b, 0x42bff051, 0x433feebe,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of exact -0", 0x100, 0x80000000, 0x3f800000, 0x80000000, 0x00000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 round up", 0x101, 0x3fc00001, 0x40200003, 0x3f000001, 0x41080004,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"div2 nearest", 0x100, 0x3fc00001, 0x40200003, 0x3f000001, 0x40080003,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"mul2 ignored with output denormals", 0x130, 0x3fc00001, 0x40200003, 0x3f000001, 0x40880003,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul4 round up", 0x101, 0x3f7fffff, 0x3f7fffff, 0x33800000, 0x40800000,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
};

const DivOmodGfx11 omod_lanes_f64[] = {
    {"mul2 overflow nearest", 0x100, 0x7fe0000000000000, 0x3ff0000000000000, 0, 0x7ff0000000000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round up", 0x104, 0x7fe0000000000000, 0x3ff0000000000000, 0, 0x7ff0000000000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round down", 0x108, 0x7fe0000000000000, 0x3ff0000000000000, 0,
     0x7fefffffffffffff, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow toward zero", 0x10c, 0x7fe0000000000000, 0x3ff0000000000000, 0,
     0x7fefffffffffffff, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 with input denormals allowed", 0x140, 0x7fe0000000000000, 0x3ff0000000000000, 0,
     0x7ff0000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with output denormals", 0x180, 0x7fe0000000000000, 0x3ff0000000000000, 0,
     0x7fe0000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with IEEE", 0x300, 0x7fe0000000000000, 0x3ff0000000000000, 0, 0x7fe0000000000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul4 overflow nearest", 0x100, 0x7fd0000000000000, 0x3ff0000000000000, 0, 0x7ff0000000000000,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"mul4 overflow round down", 0x108, 0x7fd0000000000000, 0x3ff0000000000000, 0,
     0x7fefffffffffffff, RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"div2 flushes the smallest normal", 0x100, 0x0010000000000000, 0x3ff0000000000000, 0,
     0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"div2 keeps the flushed sign", 0x100, 0x8010000000000000, 0x3ff0000000000000, 0,
     0x8000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"mul2 of a tiny negative product is +0", 0x140, 0x8000000000000001, 0x3ff0000000000000, 0,
     0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 round-down carry reaches the smallest normal", 0x108, 0x9e54000000000000,
     0x1e60000000000000, 0x800fffffffffffff, 0x8020000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 nearest flushes the same product", 0x100, 0x9e54000000000000, 0x1e60000000000000,
     0x800fffffffffffff, 0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 toward zero flushes the same product", 0x10c, 0x9e54000000000000, 0x1e60000000000000,
     0x800fffffffffffff, 0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of a tie below the smallest normal rounds at normal precision", 0x100,
     0x0010000000000000, 0x3fefffffffffffff, 0, 0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the same tie round up", 0x104, 0x0010000000000000, 0x3fefffffffffffff, 0,
     0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 keeps a signaling NaN", 0x100, 0x7ff0000000000001, 0x3ff0000000000000, 0,
     0x7ff0000000000001, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 after VCC scaling overflows nearest", 0x100, 0x7fe0000000000000, 0x3ff0000000000000,
     0x4000000000000000, 0x7ff0000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2, true},
    {"mul2 after VCC scaling overflows toward zero", 0x10c, 0x7fe0000000000000, 0x3ff0000000000000,
     0x4000000000000000, 0x7fefffffffffffff, RJ_INTERNAL_ARITH_ALU_OMOD_2, true},
    {"div2 after VCC scaling down", 0x100, 0x3810000000000000, 0x3fefffffffffffff, 0,
     0x2fffffffffffffff, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, true},
    {"mul2 clamp after overflow", 0x100, 0x7fe0000000000000, 0x3ff0000000000000, 0,
     0x3ff0000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp of a negative overflow", 0x100, 0xffe0000000000000, 0x3ff0000000000000, 0,
     0x0000000000000000, RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp keeps a NaN without DX10_CLAMP", 0x000, 0x7ff0000000000001, 0x3ff0000000000000, 0,
     0x7ff0000000000001, RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
};
} // namespace

// Active RDNA3 OMOD is accepted in strict exact and reproduces the W7900 lanes at every CPU level.
TEST(FpDivFmasGfx11, CapturedOutputModifiers) {
  using rocjitsu::arith::test::check_div_fmas_omod_gfx11;
  check_div_fmas_omod_gfx11<32, 32>(rj_internal_arith_v_div_fmas_f32_w32, omod_lanes_f32);
  check_div_fmas_omod_gfx11<64, 32>(rj_internal_arith_v_div_fmas_f32_w64, omod_lanes_f32);
  check_div_fmas_omod_gfx11<32, 64>(rj_internal_arith_v_div_fmas_f64_w32, omod_lanes_f64);
  check_div_fmas_omod_gfx11<64, 64>(rj_internal_arith_v_div_fmas_f64_w64, omod_lanes_f64);
}

// W7900 wave32 capture: lane 19 alone holds the smallest normal, which div:2 flushes while every
// other lane halves 1.0, so the flushed lane sits in a later SIMD chunk. Wave64 repeats it in
// lane 51.
template <int Lanes, typename Call> static void check_omod_flushed_lane(Call call) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      Registers<8, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        r.v[0][lane] = lane % 32 == 19 ? 0x00800000U : 0x3f800000U;
        r.v[2][lane] = 0x3f800000U;
        r.v[4][lane] = 0;
      }
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                     ~WaveMask<Lanes>(0), RJ_INTERNAL_ARITH_ALU_OMOD_HALF, r.v[6], r.v[0], r.v[2],
                     r.v[4], WaveMask<Lanes>(0), nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        EXPECT_EQ(r.v[6][lane], lane % 32 == 19 ? 0x00000000U : 0x3f000000U)
            << std::hex << cpu << '/' << RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT << " lane "
            << std::dec << lane;
      }
    }
  }
}

TEST(FpDivFmasGfx11, OmodFlushedLaneKeepsItsOperands) {
  check_omod_flushed_lane<32>(rj_internal_arith_v_div_fmas_f32_w32);
  check_omod_flushed_lane<64>(rj_internal_arith_v_div_fmas_f32_w64);
}

TEST(FpDivFmasGfx12, DirectedTinyResultAndExactFlushAtLane63) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    Registers<4, 64> r;
    r.v[0][63] = 0x80000001;
    r.v[1][63] = 0x80800001;
    r.v[2][63] = 0x80800000;
    uint32_t status = RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
    const uint64_t policy = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    ASSERT_EQ(rj_internal_arith_v_div_fmas_f32_w64_gfx12(policy | RJ_INTERNAL_ARITH_FP_ROUND_UP,
                                                         1ULL << 63, 0, r.v[3], r.v[0], r.v[1],
                                                         r.v[2], 1, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[3][63], 0x807fffffu);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_INVALID | RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW |
                          RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
    r.v[0][63] = 0;
    r.v[2][63] = 0x807fffff;
    status = 0;
    ASSERT_EQ(rj_internal_arith_v_div_fmas_f32_w64_gfx12(
                  policy | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1ULL << 63, 0, r.v[2],
                  r.v[0], r.v[1], r.v[2], 1, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[2][63], 0x80000000u);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
  }
}

namespace {

// V_DIV_FMAS_F32 conditional post-scaling witnesses.
//
// Captured on mkm2 (shark-mkm-2) on 2026-12-07 with scratch/divfmas-vcc/divfmas_vcc.hip,
// V_DIV_FMAS_F32, MODE = 0x0f0 (round-to-nearest-even, all four denormal controls enabled,
// DX10_CLAMP off, IEEE off), VCC uniform across the wave. gfx1201 and gfx1100 agreed
// bit-for-bit on every row, values and status alike, so both entry points are checked
// against the same table. Status was read from HW_REG_EXCP_FLAG_USER[0:6] on gfx1201 and
// HW_REG_TRAPSTS[0:6] on gfx1100; those seven bits are ordered exactly like
// RJ_INTERNAL_ARITH_EXCEPTION_*, so the captured byte is named rather than translated here.
//
// What these rows pin, and what they do not:
//
//  - The VCC=1 scale has magnitude 2^64 for F32. Rows 1, 2 and 8 move 1.0, FLT_MAX and
//    2^62 by exactly that factor, so the magnitude is a constant and not a function of the
//    result's exponent. The direction is chosen per lane from C: an encoded exponent above
//    the bias scales up, anything else scales down. Every row below has C = 0, so these
//    witness the downward direction only. The upward direction is not captured.
//  - Post-scaling raises status that the unscaled result does not. Rows 3 and 4 are exact
//    and silent at VCC=0 and become UNDERFLOW|INEXACT at VCC=1: the scale participates in
//    the single rounding rather than being applied to an already-rounded result. This is
//    the case that had never been captured. Row 9 pins the same order from the other side:
//    FLT_MAX*2 is OVERFLOW|INEXACT unscaled and exact once scaled (captured separately on
//    gfx1100 and gfx1201 at the same MODE).
//  - inf*0+0 returns a negative quiet NaN and raises nothing at all (row 7). DIV_FMAS
//    reports no INVALID even for an invalid multiplication. This row is the evidence for
//    that; no claim is made here about where in the implementation it is suppressed.
struct VccWitness {
  uint32_t a, b, c;
  uint32_t value[2], status[2]; // Indexed by VCC.
};

constexpr uint32_t inexact = RJ_INTERNAL_ARITH_EXCEPTION_INEXACT; // 0x20
constexpr uint32_t tiny =
    RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT; // 0x30

const VccWitness vcc_witnesses_f32[] = {
    // 1*1+0: the control. Only the value moves, by 2^-64.
    {0x3f800000U, 0x3f800000U, 0x00000000U, {0x3f800000U, 0x1f800000U}, {0, 0}},
    // FLT_MAX*1+0: the same 2^-64 from the top binade.
    {0x7f7fffffU, 0x3f800000U, 0x00000000U, {0x7f7fffffU, 0x5f7fffffU}, {0, 0}},
    // 2^-126*1+0: exact and silent unscaled, flushed to zero and tiny when scaled.
    {0x00800000U, 0x3f800000U, 0x00000000U, {0x00800000U, 0x00000000U}, {0, tiny}},
    // Smallest subnormal*1+0: the same status change one binade further down.
    {0x00000001U, 0x3f800000U, 0x00000000U, {0x00000001U, 0x00000000U}, {0, tiny}},
    // (1+2^-23)^2: INEXACT is raised either way, and scaling does not add to it.
    {0x3f800001U, 0x3f800001U, 0x00000000U, {0x3f800002U, 0x1f800002U}, {inexact, inexact}},
    // (2^-103)^2: already underflowed unscaled, so VCC changes neither value nor status.
    {0x0c000000U, 0x0c000000U, 0x00000000U, {0x00000000U, 0x00000000U}, {tiny, tiny}},
    // inf*0+0: a negative quiet NaN with no INVALID, scaled or not.
    {0x7f800000U, 0x00000000U, 0x00000000U, {0xffc00000U, 0xffc00000U}, {0, 0}},
    // (2^31)^2: exact at 2^62 and still exact at 2^-2.
    {0x4f000000U, 0x4f000000U, 0x00000000U, {0x5e800000U, 0x3e800000U}, {0, 0}},
    // FLT_MAX*2+0: overflows unscaled, but scaling by 2^-64 first leaves 2^64*(2-2^-23)
    // finite and exact. Rounding before scaling would give infinity for both VCC values.
    {0x7f7fffffU, 0x40000000U, 0x00000000U, {0x7f800000U, 0x5fffffffU}, {0x28, 0}},
};

// MODE 0x0f0 leaves DX10_CLAMP clear, which is what lets the RDNA3 entry points report.
template <int Lanes, typename Call> void check_vcc_witnesses(Call call, uint64_t mode_flags) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &row : vcc_witnesses_f32) {
      for (int vcc = 0; vcc < 2; ++vcc) {
        SCOPED_TRACE(::testing::Message() << std::hex << cpu << " a=" << row.a << " b=" << row.b
                                          << " c=" << row.c << std::dec << " vcc=" << vcc);
        Registers<8, Lanes> r;
        for (int lane = 0; lane < Lanes; ++lane) {
          r.v[0][lane] = row.a;
          r.v[2][lane] = row.b;
          r.v[4][lane] = row.c;
        }
        uint32_t status = 0;
        ASSERT_EQ(
            call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | mode_flags,
                 ~Mask(0), 0, r.v[6], r.v[0], r.v[2], r.v[4], vcc ? ~Mask(0) : Mask(0), &status),
            RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, row.status[vcc]);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(r.v[6][lane], row.value[vcc]) << lane;
        }
      }
    }
  }
}

} // namespace

// VCC can bring an overflowing FMA back into range, even when rounding toward zero.
TEST(FpDivFmasGfx12, StrictScalingBoundaries) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    Registers<8, 32> r{};
    for (auto reg : r.v) {
      reg[0] = reg[12] = 0;
    }
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    for (uint64_t rounding : {uint64_t{0}, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      r.v[0][12] = (127u + 100) << 23;
      r.v[2][12] = (127u + 50) << 23;
      ASSERT_EQ(rj_internal_arith_v_div_fmas_f32_w32_gfx12(flags | rounding, 1u << 12, 0, r.v[6],
                                                           r.v[0], r.v[2], r.v[4], 1u << 12,
                                                           nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[6][12], (127u + 86) << 23);
      r.v[0][12] = r.v[2][12] = 0;
      r.v[1][12] = (1023u + 800) << 20;
      r.v[3][12] = (1023u + 300) << 20;
      ASSERT_EQ(rj_internal_arith_v_div_fmas_f64_w32_gfx12(flags | rounding, 1u << 12, 0, r.v + 6,
                                                           r.v, r.v + 2, r.v + 4, 1u << 12,
                                                           nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[7][12], (1023u + 972) << 20);
      EXPECT_EQ(r.v[6][12], 0u);
    }
    r.v[1][0] = r.v[3][0] = 0x3ff00000;
    struct Case {
      uint32_t a_hi, b_hi, b_lo;
      uint64_t state;
      uint32_t mode, expected_hi;
    };
    const Case cases[] = {
        {0x3ff00000, 0x3ff00000, 0, 0, 0, (1023u - 128) << 20},
        {(1023u - 894) << 20, 0x3fefffff, UINT32_MAX, 0, 0, 0x00100000},
        {(1023u - 894) << 20, 0x3fefffff, UINT32_MAX, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
         0, 0},
        {(1023u - 894) << 20, 0x3ff80000, 0, 0, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0},
    };
    for (const auto &row : cases) {
      r.v[1][12] = row.a_hi;
      r.v[3][12] = row.b_hi;
      r.v[2][12] = row.b_lo;
      ASSERT_EQ(rj_internal_arith_v_div_fmas_f64_w32_gfx12(flags | row.state, 1u | (1u << 12),
                                                           row.mode, r.v + 6, r.v, r.v + 2, r.v + 4,
                                                           1u << 12, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[7][0], row.mode ? 0x3fe00000u : 0x3ff00000u);
      EXPECT_EQ(r.v[7][12], row.expected_hi);
      EXPECT_EQ(r.v[6][12], 0u);
    }
  }
}

TEST(FpDivFmasGfx12, ConditionalScalingWitnesses) {
  check_vcc_witnesses<32>(rj_internal_arith_v_div_fmas_f32_w32_gfx12, 0);
  check_vcc_witnesses<64>(rj_internal_arith_v_div_fmas_f32_w64_gfx12, 0);
}

TEST(FpDivFmasGfx11, ConditionalScalingWitnesses) {
  check_vcc_witnesses<32>(rj_internal_arith_v_div_fmas_f32_w32,
                          RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  check_vcc_witnesses<64>(rj_internal_arith_v_div_fmas_f32_w64,
                          RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
}

// Only Loose takes the _gfx942 DIV_FMAS model on gfx10. With IEEE clear it quiets a signaling NaN,
// and with output flushing and round-up it rounds a tiny result up to the minimum normal. Every
// bit-exact mode returns the RDNA3 result (tininess before rounding flushes to +0); only mode 3
// adds UNDERFLOW and INEXACT for the flushed result.
TEST(FpDivFmasGfx10, BitExactModesUseRdnaModel) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t, uint32_t *);
  using CaseCall64 = int (*)(uint64_t, uint64_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                             RegisterOperand<const uint32_t>, uint64_t, uint32_t *);
  using Op32 = CaseCall32;
  using Op64 = CaseCall64;
  struct Case {
    Op32 w32;
    Op64 w64;
    uint64_t flags;
    int words;
    uint32_t a[2], b[2], c[2], loose[2], exact[2], status3;
  };
  constexpr uint64_t tiny =
      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_ROUND_UP;
  const Case cases[] = {
      {register_case<CaseCall32, rj_internal_arith_v_div_fmas_f32_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fmas_f32_w64_gfx10>,
       0,
       1,
       {0x7f800001},
       {0x3f800000},
       {0},
       {0x7fc00001},
       {0x7f800001},
       0x100},
      {register_case<CaseCall32, rj_internal_arith_v_div_fmas_f32_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fmas_f32_w64_gfx10>,
       tiny,
       1,
       {0x3f7fffff},
       {0x00800000},
       {0},
       {0x00800000},
       {0},
       0x130},
      {register_case<CaseCall32, rj_internal_arith_v_div_fmas_f64_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fmas_f64_w64_gfx10>,
       tiny,
       2,
       {0xffffffff, 0x3fefffff},
       {0, 0x00100000},
       {0, 0},
       {0, 0x00100000},
       {0, 0},
       0x130},
  };
  constexpr uint64_t modes[] = {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const Case &c : cases) {
      for (uint64_t semantics : modes) {
        for (bool wave64 : {false, true}) {
          uint32_t x[3][2][64]{}, out[2][64]{};
          const int lane = wave64 ? 63 : 31;
          for (int w = 0; w < c.words; ++w) {
            x[0][w][lane] = c.a[w];
            x[1][w][lane] = c.b[w];
            x[2][w][lane] = c.c[w];
          }
          const uint32_t *a[] = {x[0][0], x[0][1]}, *b[] = {x[1][0], x[1][1]},
                         *cc[] = {x[2][0], x[2][1]};
          uint32_t *d[] = {out[0], out[1]};
          uint32_t status = 0x100;
          const uint64_t flags = cpu | semantics | c.flags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
          ASSERT_EQ(wave64 ? c.w64(flags, uint64_t(1) << 63, 0, d, a, b, cc, 0, &status)
                           : c.w32(flags, uint32_t(1) << 31, 0, d, a, b, cc, 0, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          const uint32_t *expected =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? c.loose : c.exact;
          for (int w = 0; w < c.words; ++w) {
            EXPECT_EQ(out[w][lane], expected[w]) << semantics << ' ' << wave64 << ' ' << w;
          }
          const bool report =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          EXPECT_EQ(status, report ? c.status3 : 0x100u) << semantics << ' ' << wave64;
        }
      }
    }
  }
}
