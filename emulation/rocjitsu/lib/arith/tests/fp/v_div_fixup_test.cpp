// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for division fixup, exceptional operands, and FP-status expectations.

#include "common/registers.h"
#include "fp/div_fixup_test.h"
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

const StatusCase status_cases_f16[] = {
    {0x3c00U, 0x3c00U, 0x3c00U, 0},
    {0x3c00U, 0x0U, 0x3c00U, RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0},
    {0x3c00U, 0x0U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x3c00U, 0x7c00U, 0x7c00U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x7c00U, 0x3c00U, 0x3c00U,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3c00U, 0x1U, 0x3c00U, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM},
};

const StatusCase status_cases_f32[] = {
    {0x3f800000U, 0x3f800000U, 0x3f800000U, 0},
    {0x3f800000U, 0x0U, 0x3f800000U, RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0},
    {0x3f800000U, 0x0U, 0x0U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x3f800000U, 0x7f800000U, 0x7f800000U, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x7f800000U, 0x3f800000U, 0x3f800000U,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3f800000U, 0x1U, 0x3f800000U, RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM},
};

const StatusCase status_cases_f64[] = {
    {0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0},
    {0x3ff0000000000000ULL, 0x0ULL, 0x3ff0000000000000ULL, RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0},
    {0x3ff0000000000000ULL, 0x0ULL, 0x0ULL, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x3ff0000000000000ULL, 0x7ff0000000000000ULL, 0x7ff0000000000000ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
    {0x7ff0000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
    {0x3ff0000000000000ULL, 0x1ULL, 0x3ff0000000000000ULL,
     RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM},
};
} // namespace

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<16, 32>(rj_internal_arith_v_div_fixup_f16_w32_gfx12,
                                                 /*gfx12=*/true, status_cases_f16);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<16, 32>(rj_internal_arith_v_div_fixup_f16_w32,
                                                 /*gfx12=*/false, status_cases_f16);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<16, 64>(rj_internal_arith_v_div_fixup_f16_w64_gfx12,
                                                 /*gfx12=*/true, status_cases_f16);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<16, 64>(rj_internal_arith_v_div_fixup_f16_w64,
                                                 /*gfx12=*/false, status_cases_f16);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<32, 32>(rj_internal_arith_v_div_fixup_f32_w32_gfx12,
                                                 /*gfx12=*/true, status_cases_f32);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<32, 32>(rj_internal_arith_v_div_fixup_f32_w32,
                                                 /*gfx12=*/false, status_cases_f32);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<32, 64>(rj_internal_arith_v_div_fixup_f32_w64_gfx12,
                                                 /*gfx12=*/true, status_cases_f32);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<32, 64>(rj_internal_arith_v_div_fixup_f32_w64,
                                                 /*gfx12=*/false, status_cases_f32);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<64, 32>(rj_internal_arith_v_div_fixup_f64_w32_gfx12,
                                                 /*gfx12=*/true, status_cases_f64);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<64, 32>(rj_internal_arith_v_div_fixup_f64_w32,
                                                 /*gfx12=*/false, status_cases_f64);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<64, 64>(rj_internal_arith_v_div_fixup_f64_w64_gfx12,
                                                 /*gfx12=*/true, status_cases_f64);
}

// Check division fixup results and status against the family reference cases.
TEST(FpDivFixupF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_div_fixup<64, 64>(rj_internal_arith_v_div_fixup_f64_w64,
                                                 /*gfx12=*/false, status_cases_f64);
}

// gfx1100 review observations distinguish IEEE-gated propagation from quieting.
// RDNA mode 3 reports INVALID for the signaling NaN.
template <int Width, int Lanes, typename Call> static void check_rdna3_ieee_nan(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr uint64_t one = Width == 16   ? 0x3c00ULL
                           : Width == 32 ? 0x3f800000ULL
                                         : 0x3ff0000000000000ULL;
  constexpr uint64_t snan = Width == 16   ? 0x7c01ULL
                            : Width == 32 ? 0x7f800001ULL
                                          : 0x7ff0000000000001ULL;
  constexpr uint64_t quiet = Width == 16   ? 0x0200ULL
                             : Width == 32 ? 0x00400000ULL
                                           : 0x0008000000000000ULL;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int operand : {1, 2}) {
      for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        Registers<8, Lanes> r;
        for (int i = 0; i < 3; ++i) {
          write_fp(r.v + 2 * i, Lanes - 1, Width, i == operand ? snan : one);
        }
        uint32_t status = 0x80000000U;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | ieee |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                       Mask(1) << (Lanes - 1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, Lanes - 1, Width), snan | (ieee ? quiet : 0));
        EXPECT_EQ(status, 0x80000000U);
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ieee,
                       Mask(1) << (Lanes - 1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, Lanes - 1, Width), snan | (ieee ? quiet : 0));
        auto before = r;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | ieee |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                       Mask(1) << (Lanes - 1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        r.expect_preserved(before, 0, 0);
        EXPECT_EQ(status, 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
      }
    }
  }
}

TEST(FpDivFixupGfx11, IeeeNanAndStatusQualification) {
  check_rdna3_ieee_nan<16, 32>(rj_internal_arith_v_div_fixup_f16_w32);
  check_rdna3_ieee_nan<16, 64>(rj_internal_arith_v_div_fixup_f16_w64);
  check_rdna3_ieee_nan<32, 32>(rj_internal_arith_v_div_fixup_f32_w32);
  check_rdna3_ieee_nan<32, 64>(rj_internal_arith_v_div_fixup_f32_w64);
  check_rdna3_ieee_nan<64, 32>(rj_internal_arith_v_div_fixup_f64_w32);
  check_rdna3_ieee_nan<64, 64>(rj_internal_arith_v_div_fixup_f64_w64);
}

template <int Width, int Lanes, bool LegacyF16 = false, typename Call, typename Cases>
static void check_gfx950_div_fixup(Call call, const Cases &cases) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  constexpr uint64_t one = Width == 16   ? 0x3c00ULL
                           : Width == 32 ? 0x3f800000ULL
                                         : 0x3ff0000000000000ULL;
  constexpr uint64_t snan = Width == 16   ? 0x7c01ULL
                            : Width == 32 ? 0x7f800001ULL
                                          : 0x7ff0000000000001ULL;
  constexpr uint64_t qnan = Width == 16   ? 0x7e00ULL
                            : Width == 32 ? 0x7fc00000ULL
                                          : 0x7ff8000000000000ULL;
  constexpr uint64_t quiet = Width == 16   ? 0x0200ULL
                             : Width == 32 ? 0x00400000ULL
                                           : 0x0008000000000000ULL;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int operand : {1, 2}) {
      for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        for (bool dx10_off : {false, true}) {
          const uint64_t mode_flags = ieee | (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
          for (uint32_t init_status : {0U, 0x80000000U}) {
            Registers<8, Lanes> r;
            for (int i = 0; i < 3; ++i) {
              write_fp(r.v + 2 * i, Lanes - 1, Width, i == operand ? snan : one);
            }
            uint32_t status = init_status;
            ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | mode_flags,
                           Mask(1) << (Lanes - 1), 0,
                           r.template operand < Width == 64 ? 2 : 1 > (6),
                           r.template operand < Width == 64 ? 2 : 1 > (0),
                           r.template operand < Width == 64 ? 2 : 1 > (2),
                           r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(read_fp(r.v + 6, Lanes - 1, Width), snan | (ieee ? quiet : 0));
            EXPECT_EQ(status, init_status);

            status = init_status;
            ASSERT_EQ(
                call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | mode_flags,
                     Mask(1) << (Lanes - 1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(read_fp(r.v + 6, Lanes - 1, Width), snan | (ieee ? quiet : 0));
            EXPECT_EQ(status, init_status | (dx10_off ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0U));
          }
        }
      }
    }
    for (const auto &test : cases) {
      for (bool dx10_off : {false, true}) {
        Registers<8, Lanes> r;
        const int lane = Lanes - 1;
        write_fp(r.v, lane, Width, test.a);
        write_fp(r.v + 2, lane, Width, test.b);
        write_fp(r.v + 4, lane, Width, test.c);
        uint32_t status = 0;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                           (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
                       Mask(1) << lane, 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, dx10_off ? test.causes : 0U);
      }
    }
    // MI350X Wave 3A witnesses distinguishing fixup_exceptions from fixup_legacy_exceptions:
    // DIV0 (idx=36: b=0, c=subnormal -> 0x04 without INPUT_DENORM) and qNaN (idx=57: b=qNaN,
    // c=subnormal -> 0x00 without INPUT_DENORM), plus RTZ overflow recovery in mode 3.
    Registers<8, Lanes> r;
    write_fp(r.v, 0, Width, 0);
    write_fp(r.v + 2, 0, Width, 0);
    write_fp(r.v + 4, 0, Width, 1); // subnormal numerator divided by zero -> DIV0 only
    uint32_t status = 0;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                       RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                   Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0);

    write_fp(r.v + 2, 0, Width, qnan);
    status = 0;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                       RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                   Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0U);

    // MI350X FP_DENORM=0..3 micro-probe (div_cvt_micro.bin idx=15..17):
    // - A=C=subnormal, B=1.0: FP_DENORM=1 (allow input, flush output) keeps subnormal A and raises
    //   INPUT_DENORM (0x02); FP_DENORM=2 (flush input, allow output) flushes C to +0 and returns 0
    //   with status==0.
    // - (Inf, subnormal, 1.0) under RNE and RTZ: input flushing produces Inf and DIV0 (0x04) across
    //   all widths (including F16 RTZ, which uses scalar run_flushed), whereas preserved inputs
    //   recover Inf (RNE) or max-finite (RTZ) with OVERFLOW|INEXACT|INPUT_DENORM (0x2a).
    constexpr uint64_t inf = Width == 16   ? 0x7c00ULL
                             : Width == 32 ? 0x7f800000ULL
                                           : 0x7ff0000000000000ULL;
    write_fp(r.v, 0, Width, 1);
    write_fp(r.v + 2, 0, Width, one);
    write_fp(r.v + 4, 0, Width, 1);
    for (uint64_t denorm : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      status = 0;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                         denorm,
                     Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      const bool flush_in = (denorm & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
      EXPECT_EQ(read_fp(r.v + 6, 0, Width), flush_in ? 0ULL : 1ULL);
      EXPECT_EQ(status, flush_in ? 0U : RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM);
    }

    write_fp(r.v, 0, Width, inf);
    write_fp(r.v + 2, 0, Width, 1);
    write_fp(r.v + 4, 0, Width, one);
    for (uint64_t rnd : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                         RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      for (bool flush_both : {false, true}) {
        status = 0;
        const uint64_t fl = flush_both ? (RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)
                                       : 0;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                           rnd | fl,
                       Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const bool to_max_finite = !flush_both && (rnd == RJ_INTERNAL_ARITH_FP_ROUND_DOWN ||
                                                   rnd == RJ_INTERNAL_ARITH_FP_ROUND_ZERO);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), to_max_finite ? inf - 1 : inf);
        EXPECT_EQ(status, flush_both ? RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0
                                     : (RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW |
                                        RJ_INTERNAL_ARITH_EXCEPTION_INEXACT |
                                        RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM));
      }
    }

    constexpr int kRegs = Width == 64 ? 2 : 1;
    const auto invoke = [&](uint64_t fl, Mask mask, uint64_t mod, auto &reg, uint32_t *st) {
      return call(fl, mask, mod, reg.template operand<kRegs>(6), reg.template operand<kRegs>(0),
                  reg.template operand<kRegs>(2), reg.template operand<kRegs>(4), st);
    };

    // Encoded CLAMP (all four ops) and qualified OMOD_2 (non-legacy F16/F32/F64) suppress TRAPSTS
    // in mode 3 while matching MI350X numeric results across active and inactive OMOD_2.
    write_fp(r.v, 0, Width, one);
    write_fp(r.v + 2, 0, Width, 0);
    write_fp(r.v + 4, 0, Width, one);
    for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (bool dx10_off : {false, true}) {
        status = 0x40U;
        ASSERT_EQ(invoke(cpu | sem | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                             (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
                         Mask(1), RJ_INTERNAL_ARITH_ALU_CLAMP, r, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), one);
        EXPECT_EQ(status, 0x40U);
      }
    }
    write_fp(r.v + 2, 0, Width, snan);
    status = 0x40U;
    ASSERT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                     Mask(1), RJ_INTERNAL_ARITH_ALU_CLAMP, r, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(r.v + 6, 0, Width), snan | quiet);
    EXPECT_EQ(status, 0x40U);

    if constexpr (!LegacyF16) {
      write_fp(r.v, 0, Width, one);
      write_fp(r.v + 2, 0, Width, 0);
      write_fp(r.v + 4, 0, Width, one);
      status = 0x40U;
      ASSERT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, 0, Width), inf);
      EXPECT_EQ(status, 0x40U);

      // Active OMOD_2 (IEEE=0, FLUSH_OUTPUT_DENORMALS=1) scales max_finite across modes 1-3,
      // honoring RTZ overflow under FLUSH_INPUT_DENORMALS and preserving IEEE=0 sNaNs.
      write_fp(r.v, 0, Width, inf - 1);
      write_fp(r.v + 2, 0, Width, one);
      write_fp(r.v + 4, 0, Width, inf - 1);
      for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        status = 0x40U;
        ASSERT_EQ(invoke(cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                         Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), inf);
        EXPECT_EQ(status, 0x40U);

        status = 0x40U;
        ASSERT_EQ(invoke(cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                             RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                             RJ_INTERNAL_ARITH_FP_ROUND_ZERO,
                         Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), inf - 1);
        EXPECT_EQ(status, 0x40U);
      }
      write_fp(r.v + 2, 0, Width, snan);
      status = 0x40U;
      ASSERT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 6, 0, Width), snan);
      EXPECT_EQ(status, 0x40U);

      // MI350X div_cvt_micro (m050_noieee_d1_rne: IEEE=0, inputs preserved, outputs flushed):
      // plain FIXUP keeps a subnormal quotient whose doubled magnitude would reach the normal
      // range, whereas active mul:2 flushes the subnormal quotient to +0.0 before doubling.
      constexpr uint64_t sub_p =
          Width == 16 ? 0x0273ULL : (Width == 32 ? 0x007fffffULL : 0x800fffffffffffffULL);
      constexpr uint64_t norm_b =
          Width == 16 ? 0x0aa0ULL : (Width == 32 ? 0x437f8000ULL : 0x3feffffffffffffeULL);
      constexpr uint64_t norm_c =
          Width == 16 ? 0xbb95ULL : (Width == 32 ? 0x3c007c01ULL : 0x0010000000000000ULL);
      constexpr uint64_t plain_sub =
          Width == 16 ? 0x8273ULL : (Width == 32 ? 0x007fffffULL : 0x000fffffffffffffULL);
      write_fp(r.v, 0, Width, sub_p);
      write_fp(r.v + 2, 0, Width, norm_b);
      write_fp(r.v + 4, 0, Width, norm_c);
      for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        const uint64_t d1_rne = cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        status = 0x40U;
        ASSERT_EQ(invoke(d1_rne, Mask(1), 0, r, &status), RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), plain_sub);
        status = 0x40U;
        ASSERT_EQ(invoke(d1_rne, Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), 0ULL);
        EXPECT_EQ(status, 0x40U);
      }
      if constexpr (Width == 16) {
        // Also verify (P, B, C) = (0x0200, 0x4000, 0x0400) where 2 * P == smallest normal 0x0400.
        write_fp(r.v, 0, 16, 0x0200U);
        write_fp(r.v + 2, 0, 16, 0x4000U);
        write_fp(r.v + 4, 0, 16, 0x0400U);
        for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
          const uint64_t d1_rne = cpu | sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
          status = 0x40U;
          ASSERT_EQ(invoke(d1_rne, Mask(1), 0, r, &status), RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(read_fp(r.v + 6, 0, 16), 0x0200ULL);
          ASSERT_EQ(invoke(d1_rne, Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(read_fp(r.v + 6, 0, 16), 0ULL);
          EXPECT_EQ(status, 0x40U);
        }
      }
    }

    // Unmeasured controls (OMOD_4/OMOD_HALF, CLAMP|OMOD_2, active OMOD_2+RUP/FP16_OVFL, legacy
    // F16 OMOD_2, and F16 DPP) reject cleanly without modifying VDST or TRAPSTS.
    r.v[6][0] = 0xdeadbeefU;
    status = 0xa5U;
    for (uint64_t bad_mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF),
          uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                       Mask(1), bad_mod, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       Mask(1), bad_mod, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    }
    EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                         RJ_INTERNAL_ARITH_FP_ROUND_UP,
                     Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    if constexpr (LegacyF16) {
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    }
    if constexpr (Width == 16) {
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP16_OVFL,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(1),
                       RJ_INTERNAL_ARITH_DPP8, r, &status),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
    // Inactive OMOD_4 (with IEEE set) and F16 DPP16 quad broadcast succeed in mode 2 and return
    // UNSUPPORTED_FP_STATUS in mode 3; non-F16 widths also ignore FP16_OVFL on active OMOD_2.
    {
      Registers<8, 64> ok;
      write_fp(ok.v, 0, Width, one);
      write_fp(ok.v + 2, 0, Width, one);
      write_fp(ok.v + 4, 0, Width, one);
      EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                       Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_4, ok, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(ok.v + 6, 0, Width), one);
      if constexpr (Width == 16) {
        write_fp(ok.v, 0, 16, 0x4000U);
        write_fp(ok.v, 1, 16, one);
        write_fp(ok.v + 2, 1, 16, one);
        write_fp(ok.v + 4, 1, 16, 0x4000U);
        const uint64_t quad_bcast0 = RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_ROW_MASK |
                                     RJ_INTERNAL_ARITH_DPP_BANK_MASK;
        EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                             RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                         Mask(3), quad_bcast0, ok, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(read_fp(ok.v + 6, 1, 16), 0x4000ULL);
        EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                             RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                         Mask(3), quad_bcast0, ok, &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      } else if constexpr (!LegacyF16) {
        EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                             RJ_INTERNAL_ARITH_FP16_OVFL,
                         Mask(1), RJ_INTERNAL_ARITH_ALU_OMOD_2, ok, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
      }
    }
    EXPECT_EQ(invoke(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                     Mask(1), 0, r, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(r.v[6][0], 0xdeadbeefU);
    EXPECT_EQ(status, 0xa5U);
  }
}

TEST(FpDivFixupGfx950, IeeeNanAndStatusQualification) {
  check_gfx950_div_fixup<16, 32>(rj_internal_arith_v_div_fixup_f16_w32_gfx950, status_cases_f16);
  check_gfx950_div_fixup<16, 64>(rj_internal_arith_v_div_fixup_f16_w64_gfx950, status_cases_f16);
  check_gfx950_div_fixup<16, 32, true>(rj_internal_arith_v_div_fixup_legacy_f16_w32_gfx950,
                                       status_cases_f16);
  check_gfx950_div_fixup<16, 64, true>(rj_internal_arith_v_div_fixup_legacy_f16_w64_gfx950,
                                       status_cases_f16);
  check_gfx950_div_fixup<32, 32>(rj_internal_arith_v_div_fixup_f32_w32_gfx950, status_cases_f32);
  check_gfx950_div_fixup<32, 64>(rj_internal_arith_v_div_fixup_f32_w64_gfx950, status_cases_f32);
  check_gfx950_div_fixup<64, 32>(rj_internal_arith_v_div_fixup_f64_w32_gfx950, status_cases_f64);
  check_gfx950_div_fixup<64, 64>(rj_internal_arith_v_div_fixup_f64_w64_gfx950, status_cases_f64);
}

TEST(FpDivFixupGfx11, EmptyExecAndInvalidControlsDoNotReadOperands) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  for (auto call : {register_case<CaseCall32, rj_internal_arith_v_div_fixup_f32_w32>,
                    register_case<CaseCall32, rj_internal_arith_v_div_fixup_f64_w32>}) {
    for (uint64_t fp : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      for (uint64_t mode : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP),
                            uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        uint32_t status = 0x80000000U;
        EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                           RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | fp,
                       0, mode, nullptr, nullptr, nullptr, nullptr, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | fp, 1,
                       mode | (1ULL << 30), nullptr, nullptr, nullptr, nullptr, &status),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
        EXPECT_EQ(status, 0x80000000U);
      }
    }
  }
}

// Raw OMOD suppresses the RDNA3 cause. IEEE clear preserves the selected sNaN.
TEST(FpDivFixupF16, Rdna3OmodQualification) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      Registers<4, 64> r;
      for (int lane = 0; lane < 64; ++lane) {
        r.v[0][lane] = r.v[2][lane] = 0x3c00;
        r.v[1][lane] = 0x7c01;
        r.v[3][lane] = 0x1234;
      }
      const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
      uint32_t status = 0x40;
      for (bool wide : {false, true}) {
        for (uint64_t exec_mask : {0ULL, 1ULL}) {
          r.v[3][0] = 0x1234;
          const int result =
              wide ? rj_internal_arith_v_div_fixup_f16_w64(flags, exec_mask,
                                                           RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3],
                                                           r.v[0], r.v[1], r.v[2], &status)
                   : rj_internal_arith_v_div_fixup_f16_w32(flags, uint32_t(exec_mask),
                                                           RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3],
                                                           r.v[0], r.v[1], r.v[2], &status);
          EXPECT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
          const uint64_t invalid_flags[] = {RJ_INTERNAL_ARITH_ALU_OMOD_2 | (1ULL << 30),
                                            RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_DPP8 |
                                                RJ_INTERNAL_ARITH_DPP16};
          for (uint64_t invalid : invalid_flags) {
            EXPECT_EQ(wide ? rj_internal_arith_v_div_fixup_f16_w64(
                                 flags, exec_mask, invalid, r.v[3], r.v[0], r.v[1], r.v[2], &status)
                           : rj_internal_arith_v_div_fixup_f16_w32(flags, uint32_t(exec_mask),
                                                                   invalid, r.v[3], r.v[0], r.v[1],
                                                                   r.v[2], &status),
                      RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
          }
          EXPECT_EQ(r.v[3][0], !exec_mask ? 0x1234u : 0x7c01u);
          EXPECT_EQ(status, 0x40u);
        }
      }
    }
  }
}

// gfx1201 captures: an OMOD overflow of a finite F16 quotient follows the guest rounding mode
// unless FP16_OVFL saturates it to the largest finite value. Directed modes give the largest
// finite value only when rounding toward zero for the result's sign.
TEST(FpDivFixupF16Gfx12, OmodOverflowRounding) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t p, b, c;
    uint64_t flags;
    uint32_t expected;
  } cases[] = {
      {0x7bff, 0x0001, 0x0001, 0, 0x7c00},
      {0x7bff, 0x83ff, 0x0001, 0, 0xfc00},
      {0x7bff, 0x0001, 0x0001, RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0x7bff},
      {0x7bff, 0x83ff, 0x0001, RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0xfbff},
      {0x7bff, 0x3c00, 0x0001, RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0x7bff},
      {0x7bff, 0xbc00, 0x3c00, RJ_INTERNAL_ARITH_FP_ROUND_UP, 0xfbff},
      {0x7bff, 0xbc00, 0x3c00, RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0xfc00},
      {0x7bff, 0x3c00, 0x3c00, RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x7bff},
      {0x7bff, 0x3c00, 0x3c00, RJ_INTERNAL_ARITH_FP_ROUND_UP, 0x7c00},
      {0x7bff, 0x0001, 0x0001, RJ_INTERNAL_ARITH_FP16_OVFL, 0x7bff},
      {0x7bff, 0x83ff, 0x0001, RJ_INTERNAL_ARITH_FP16_OVFL, 0xfbff},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &sample : cases) {
      for (uint64_t omod :
           {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4)}) {
        SCOPED_TRACE(::testing::Message()
                     << std::hex << cpu << '/' << sample.b << '/' << sample.flags << '/' << omod);
        Registers<4, 64> r;
        for (int lane = 0; lane < 64; ++lane) {
          r.v[0][lane] = sample.p;
          r.v[1][lane] = sample.b;
          r.v[2][lane] = sample.c;
        }
        const uint64_t flags =
            cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | sample.flags;
        // Check each wave size on its own destination writes.
        for (bool wide : {false, true}) {
          for (int lane = 0; lane < 64; ++lane) {
            r.v[3][lane] = 0x1234;
          }
          ASSERT_EQ(wide ? rj_internal_arith_v_div_fixup_f16_w64_gfx12(
                               flags, ~0ULL, omod, r.v[3], r.v[0], r.v[1], r.v[2], nullptr)
                         : rj_internal_arith_v_div_fixup_f16_w32_gfx12(
                               flags, ~0U, omod, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          for (int lane = 0; lane < (wide ? 64 : 32); ++lane) {
            EXPECT_EQ(r.v[3][lane] & 0xffffU, sample.expected) << wide << '/' << lane;
          }
        }
      }
    }
  }
}

// Compare inherited CDNA policies across CPUs, with literal NaN/status witnesses.
template <int Width, int Lanes, bool Older, typename Call> static void check_cdna_fixup(Call call) {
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
      uint64_t mode = uint64_t((sample >> 2) & 3) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
                      (sample & 32 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0) |
                      (sample & 16 ? RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_C : 0);
      if constexpr (Width == 16) {
        flags |= sample & 16 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0;
        mode |= sample & 1 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_C |
                                 RJ_INTERNAL_ARITH_ALU_HIGH_D
                           : 0;
      }
      const Mask exec_mask = Mask(0xaaaaaaaaaaaaaaaaULL) | 1;
      const int destination = sample & 1 ? 0 : 6;
      auto expected = input, actual = input;
      uint32_t expected_status = 0x40, status = 0x40;
      ASSERT_EQ(call(flags, exec_mask, mode,
                     expected.template operand < Width == 64 ? 2 : 1 > (destination),
                     expected.template operand < Width == 64 ? 2 : 1 > (0),
                     expected.template operand < Width == 64 ? 2 : 1 > (2),
                     expected.template operand < Width == 64 ? 2 : 1 > (4), &expected_status),
                0);
      ASSERT_EQ(call(flags | cpu, exec_mask, mode,
                     actual.template operand < Width == 64 ? 2 : 1 > (destination),
                     actual.template operand < Width == 64 ? 2 : 1 > (0),
                     actual.template operand < Width == 64 ? 2 : 1 > (2),
                     actual.template operand < Width == 64 ? 2 : 1 > (4), &status),
                0);
      EXPECT_EQ(status, expected_status);
      actual.expect_preserved(input, destination, Width == 64 ? 2 : 1);
      for (int reg = 0; reg < (Width == 64 ? 2 : 1); ++reg) {
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(actual.v[destination + reg][lane], expected.v[destination + reg][lane]);
        }
      }
    }
    constexpr uint64_t one = Width == 16   ? 0x3c00ULL
                             : Width == 32 ? 0x3f800000ULL
                                           : 0x3ff0000000000000ULL;
    constexpr uint64_t inf = Width == 16   ? 0x7c00ULL
                             : Width == 32 ? 0x7f800000ULL
                                           : 0x7ff0000000000000ULL;
    constexpr uint64_t quiet = Width == 16   ? 0x200ULL
                               : Width == 32 ? 0x400000ULL
                                             : 0x8000000000000ULL;
    Registers<8, Lanes> r;
    write_fp(r.v, 0, Width, one);
    write_fp(r.v + 2, 0, Width, one);
    // Distinguish the two NaN payloads to check that source 2 takes priority.
    write_fp(r.v + 2, 0, Width, inf | quiet | 2);
    write_fp(r.v + 4, 0, Width, inf | 1);
    uint32_t status = 0x40;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(1), 0,
                   r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), &status),
              0);
    EXPECT_EQ(read_fp(r.v + 6, 0, Width), inf | quiet | 1);
    EXPECT_EQ(status, 0x40U);
    write_fp(r.v + 2, 0, Width, 1);
    for (bool flush : {false, true}) {
      status = 0x40;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                         (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0),
                     Mask(1), RJ_INTERNAL_ARITH_ALU_CLAMP,
                     r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), &status),
                0);
      EXPECT_EQ(read_fp(r.v + 6, 0, Width), 0U);
      EXPECT_EQ(status, 0x40U);
    }
    write_fp(r.v + 2, 0, Width, 0);
    write_fp(r.v + 4, 0, Width, one);
    status = 0x40;
    ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(1),
                   RJ_INTERNAL_ARITH_ALU_CLAMP, r.template operand < Width == 64 ? 2 : 1 > (6),
                   r.template operand < Width == 64 ? 2 : 1 > (0),
                   r.template operand < Width == 64 ? 2 : 1 > (2),
                   r.template operand < Width == 64 ? 2 : 1 > (4), &status),
              0);
    EXPECT_EQ(read_fp(r.v + 6, 0, Width), one);
    EXPECT_EQ(status, 0x40U);
    // Directed overflow recovery chooses max-finite for positive RTZ/RTN.
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      write_fp(r.v, 0, Width, inf);
      write_fp(r.v + 2, 0, Width, one);
      write_fp(r.v + 4, 0, Width, one);
      const auto flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | (uint64_t(rounding) << 24);
      ASSERT_EQ(call(flags, Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                     r.template operand < Width == 64 ? 2 : 1 > (0),
                     r.template operand < Width == 64 ? 2 : 1 > (2),
                     r.template operand < Width == 64 ? 2 : 1 > (4), nullptr),
                0);
      EXPECT_EQ(read_fp(r.v + 6, 0, Width), rounding < 2 ? inf : inf - 1);
      if constexpr (Width == 16) {
        // Directed rounding uses scalar packing, including its input-flush policy.
        write_fp(r.v, 0, Width, one);
        write_fp(r.v + 2, 0, Width, 1);
        ASSERT_EQ(call(flags | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, Mask(1), 0,
                       r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), nullptr),
                  0);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), inf);
      }
      if constexpr (Width != 16) {
        // The exponent-gap recovery is below half the smallest subnormal.
        write_fp(r.v, 0, Width, one);
        write_fp(r.v + 2, 0, Width, inf - 1);
        write_fp(r.v + 4, 0, Width, 1);
        ASSERT_EQ(call(flags, Mask(1), 0, r.template operand < Width == 64 ? 2 : 1 > (6),
                       r.template operand < Width == 64 ? 2 : 1 > (0),
                       r.template operand < Width == 64 ? 2 : 1 > (2),
                       r.template operand < Width == 64 ? 2 : 1 > (4), nullptr),
                  0);
        EXPECT_EQ(read_fp(r.v + 6, 0, Width), rounding == 1 ? 1U : 0U);
      }
    }
  }
  EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(0), 0, nullptr,
                 nullptr, nullptr, nullptr, nullptr),
            RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
}

// gfx1100 IEEE=0 capture (hw1100-noieee) lanes at their MODE. FP16_OVFL saturates the
// recovered overflow before OMOD; OMOD scales the flushed result and then flushes to signed
// zero; IEEE clear keeps a selected sNaN under OMOD. The MODE 0x0c and 0x04 rows are separate
// gfx1100 (W7900) lanes: an OMOD overflow rounds toward zero to max-finite but up to infinity.
TEST(FpDivFixupF16Gfx11, CapturedOverflowOmodAndNan) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t guest_mode, p, b, c;
    uint64_t omod;
    uint32_t expected;
  } cases[] = {
      {0x800030, 0x7c00, 0x0400, 0x0400, 0, 0x7bff},
      {0x8000f0, 0x7c00, 0x0001, 0x0001, 0, 0x7bff},
      {0x80003a, 0x7c00, 0xbc00, 0x0400, 0, 0xfbff},
      {0x800000, 0x7c00, 0x0400, 0x0400, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7bff},
      {0x800000, 0x7c00, 0x0400, 0x0400, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x77ff},
      {0x000000, 0x83ff, 0x0400, 0x0400, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x0000},
      {0x000000, 0x83ff, 0x0400, 0x0400, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x0000},
      {0x000000, 0x0400, 0xbc00, 0x0400, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x8000},
      {0x000050, 0x0001, 0x83ff, 0x0001, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x0000},
      {0x000050, 0x0400, 0x83ff, 0x0001, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x8000},
      {0x000000, 0x0000, 0x7c01, 0x0000, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7c01},
      {0x000000, 0x0000, 0x7c01, 0x0000, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x7c01},
      {0x000000, 0x0000, 0x7c01, 0x0000, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x7c01},
      {0x00000c, 0x7bff, 0x3c00, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7bff},
      {0x000004, 0x7bff, 0x3c00, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7c00},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (const auto &sample : cases) {
      for (bool wide : {false, true}) {
        SCOPED_TRACE(::testing::Message() << std::hex << cpu << '/' << sample.guest_mode << '/'
                                          << sample.p << '/' << sample.omod << '/' << wide);
        Registers<4, 64> r;
        for (int lane = 0; lane < 64; ++lane) {
          r.v[0][lane] = 0xdc3a0000 | sample.p;
          r.v[1][lane] = 0x6a9e0000 | sample.b;
          r.v[2][lane] = 0x96e90000 | sample.c;
          r.v[3][lane] = 0xa5a5a5a5;
        }
        // Translate the F16 MODE fields; the capture leaves DX10_CLAMP and IEEE clear.
        const uint32_t m = sample.guest_mode;
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                               (uint64_t((m >> 2) & 3) << 24) |
                               (m & 0x40 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                               (m & 0x80 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) |
                               (m & 0x800000 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
        ASSERT_EQ(wide ? rj_internal_arith_v_div_fixup_f16_w64(flags, ~0ULL, sample.omod, r.v[3],
                                                               r.v[0], r.v[1], r.v[2], nullptr)
                       : rj_internal_arith_v_div_fixup_f16_w32(flags, ~0U, sample.omod, r.v[3],
                                                               r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(r.v[3][lane], wide || lane < 32 ? 0xa5a50000 | sample.expected : 0xa5a5a5a5)
              << lane;
        }
      }
    }
  }
}

TEST(CdnaDivFixup, Arithmetic) {
  check_cdna_fixup<16, 32, true>(rj_internal_arith_v_div_fixup_f16_w32_gfx942);
  check_cdna_fixup<16, 64, true>(rj_internal_arith_v_div_fixup_f16_w64_gfx942);
  check_cdna_fixup<32, 32, true>(rj_internal_arith_v_div_fixup_f32_w32_gfx942);
  check_cdna_fixup<32, 64, true>(rj_internal_arith_v_div_fixup_f32_w64_gfx942);
  check_cdna_fixup<64, 32, true>(rj_internal_arith_v_div_fixup_f64_w32_gfx942);
  check_cdna_fixup<64, 64, true>(rj_internal_arith_v_div_fixup_f64_w64_gfx942);
  check_cdna_fixup<16, 32, false>(rj_internal_arith_v_div_fixup_f16_w32_gfx1250);
  check_cdna_fixup<32, 32, false>(rj_internal_arith_v_div_fixup_f32_w32_gfx1250);
  check_cdna_fixup<64, 32, false>(rj_internal_arith_v_div_fixup_f64_w32_gfx1250);
}

// Legacy names share the inherited CDNA numerical and API contract.
TEST(CdnaDivFixup, LegacyHalf) {
  check_cdna_fixup<16, 32, true>(rj_internal_arith_v_div_fixup_legacy_f16_w32);
  check_cdna_fixup<16, 64, true>(rj_internal_arith_v_div_fixup_legacy_f16_w64);
}

// Inherited promoted narrowing and recovery stay separate from RDNA's output stage.
TEST(CdnaDivFixup, HalfOutputOrder) {
  using namespace rocjitsu::arith::test;
  struct Case {
    uint32_t p, c, omod, expected;
    uint64_t flags;
  };
  const Case cases[] = {
      {0x8400, 0xbc00, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS},
      {0x7bff, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7c00,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x7c00, 0x3c00, 0, 0x7c00, RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7c00, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_FP_ROUND_DOWN | RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7c00, 0xbc00, 0, 0xfbff, RJ_INTERNAL_ARITH_FP_ROUND_UP | RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7c00, 0xbc00, 0, 0xfc00, RJ_INTERNAL_ARITH_FP_ROUND_DOWN | RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7c00, 0x3c00, 0, 0x7c00, RJ_INTERNAL_ARITH_FP_ROUND_UP | RJ_INTERNAL_ARITH_FP16_OVFL},
      {0x7c00, 0x3c00, 0, 0x7bff, RJ_INTERNAL_ARITH_FP_ROUND_ZERO},
      {0x7bff, 0x3c00, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7bff,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP16_OVFL}};
  for (auto cpu : supported_cpu_levels()) {
    for (auto call : {rj_internal_arith_v_div_fixup_f16_w32_gfx942,
                      rj_internal_arith_v_div_fixup_f16_w32_gfx1250,
                      rj_internal_arith_v_div_fixup_legacy_f16_w32}) {
      for (auto test : cases) {
        Registers<4, 32> r;
        r.v[0][0] = test.p;
        r.v[1][0] = 0x3c00;
        r.v[2][0] = test.c;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT | test.flags, 1,
                       test.omod, r.v[3], r.v[0], r.v[1], r.v[2], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0] & 0xffffU, test.expected) << cpu << '/' << test.omod;
      }
    }
  }
}

namespace {
using rocjitsu::arith::test::DivOmodGfx11;

// W7900 (gfx1100, ROCm 7.2) wave32 lanes captured on 2026-11-18 with the omod3 probe, the
// hardware MODE word written per lane (F16 rounding in bits 3:2, F16 denormals in 7:6, DX10_CLAMP
// bit 8, IEEE bit 9, FP16_OVFL bit 23). OMOD is active only with output denormals flushed and IEEE
// clear. The result sign is B^C, not P's. FP16_OVFL saturates the fixed-up value before OMOD, and
// an OMOD overflow follows the guest rounding; a denormal quotient becomes +0 before the scale,
// the smallest normal halved keeps its sign; the selected sNaN passes through; CLAMP applies last.
const DivOmodGfx11 omod_lanes_f16[] = {
    {"mul2 overflow nearest", 0x100, 0x7bff, 0x3c00, 0x3c00, 0x7c00, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round up", 0x104, 0x7bff, 0x3c00, 0x3c00, 0x7c00, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow round down", 0x108, 0x7bff, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow toward zero", 0x10c, 0x7bff, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow saturates with FP16_OVFL", 0x800100, 0x7bff, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow saturates with FP16_OVFL round up", 0x800104, 0x7bff, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 overflow takes the sign of B^C", 0x100, 0xfbff, 0x3c00, 0x3c00, 0x7c00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 with input denormals allowed", 0x140, 0x7bff, 0x3c00, 0x3c00, 0x7c00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with output denormals", 0x180, 0x7bff, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 ignored with IEEE", 0x300, 0x7bff, 0x3c00, 0x3c00, 0x7bff, RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul4 overflow nearest", 0x100, 0x7800, 0x3c00, 0x3c00, 0x7c00, RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"mul4 overflow toward zero", 0x10c, 0x7800, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"mul4 negative overflow nearest", 0x100, 0x7bff, 0xbc00, 0x3c00, 0xfc00,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"mul4 negative ignored with output denormals", 0x180, 0x7bff, 0xbc00, 0x3c00, 0xfbff,
     RJ_INTERNAL_ARITH_ALU_OMOD_4},
    {"div2 flushes the smallest normal", 0x100, 0x0400, 0x3c00, 0x3c00, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"div2 keeps the flushed sign of B^C", 0x100, 0x0400, 0xbc00, 0x3c00, 0x8000,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"mul2 of a negative normal", 0x100, 0x0401, 0xbc00, 0x3c00, 0x8801,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of a denormal quotient is +0", 0x140, 0x0001, 0x3c00, 0x3c00, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the largest denormal quotient is +0", 0x140, 0x03ff, 0x3c00, 0x3c00, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the recovered overflow nearest", 0x100, 0x7c00, 0x3c00, 0x3c00, 0x7c00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the recovered overflow with FP16_OVFL", 0x800100, 0x7c00, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of the recovered overflow toward zero", 0x10c, 0x7c00, 0x3c00, 0x3c00, 0x7bff,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 keeps the selected signaling NaN", 0x100, 0x3c00, 0x7c01, 0x3c00, 0x7c01,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"IEEE quiets the selected NaN and ignores mul2", 0x300, 0x3c00, 0x7c01, 0x3c00, 0x7e01,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 of a division by zero", 0x100, 0x3c00, 0x0000, 0x3c00, 0x7c00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"div2 of a zero numerator", 0x100, 0x3c00, 0x3c00, 0x0000, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_HALF},
    {"mul2 of flushed denormal operands is NaN", 0x100, 0x0001, 0x0001, 0x0001, 0xfe00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 with denormal operands kept", 0x140, 0x0400, 0x0001, 0x0001, 0x0800,
     RJ_INTERNAL_ARITH_ALU_OMOD_2},
    {"mul2 clamp after overflow", 0x100, 0x7bff, 0x3c00, 0x3c00, 0x3c00,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp of a negative overflow", 0x100, 0x7bff, 0xbc00, 0x3c00, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp of a NaN with DX10_CLAMP", 0x100, 0x3c00, 0x7c01, 0x3c00, 0x0000,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
    {"mul2 clamp keeps a NaN without DX10_CLAMP", 0x000, 0x3c00, 0x7c01, 0x3c00, 0x7c01,
     RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP},
};
} // namespace

// Active RDNA3 OMOD is accepted in strict exact and reproduces the W7900 lanes at every CPU level.
TEST(FpDivFixupF16Gfx11, CapturedOutputModifiers) {
  using rocjitsu::arith::test::check_div_fixup_f16_omod_gfx11;
  check_div_fixup_f16_omod_gfx11<32>(rj_internal_arith_v_div_fixup_f16_w32, omod_lanes_f16);
  check_div_fixup_f16_omod_gfx11<64>(rj_internal_arith_v_div_fixup_f16_w64, omod_lanes_f16);
}

// W7900 wave32 capture at MODE 0x10c (toward zero, flushed): lane 19 alone holds the largest finite
// quotient, which mul:2 overflows to max-finite while every other lane doubles 1.0.
template <int Lanes, typename Call> static void check_omod_overflow_lane(Call call) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      Registers<4, Lanes> r;
      for (int lane = 0; lane < Lanes; ++lane) {
        r.v[0][lane] = lane % 32 == 19 ? 0x7bffU : 0x3c00U;
        r.v[1][lane] = r.v[2][lane] = 0x3c00U;
        r.v[3][lane] = 0xa5a5a5a5U;
      }
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         RJ_INTERNAL_ARITH_FP_ROUND_ZERO |
                         RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                     ~WaveMask<Lanes>(0), RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[3], r.v[0], r.v[1],
                     r.v[2], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        EXPECT_EQ(r.v[3][lane], lane % 32 == 19 ? 0xa5a57bffU : 0xa5a54000U)
            << std::hex << cpu << '/' << RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT << " lane "
            << std::dec << lane;
      }
    }
  }
}

TEST(FpDivFixupF16Gfx11, OmodOverflowLaneKeepsItsOperands) {
  check_omod_overflow_lane<32>(rj_internal_arith_v_div_fixup_f16_w32);
  check_omod_overflow_lane<64>(rj_internal_arith_v_div_fixup_f16_w64);
  check_omod_overflow_lane<32>(rj_internal_arith_v_div_fixup_f16_w32_gfx950);
  check_omod_overflow_lane<64>(rj_internal_arith_v_div_fixup_f16_w64_gfx950);
}

// Only Loose takes the _gfx942 FIXUP model on gfx10. With IEEE clear it quiets a signaling NaN
// numerator, and FP16 OMOD keeps a denormal result despite output flushing. Every bit-exact mode
// returns the RDNA3 result; only mode 3 adds INVALID for the signaling NaN.
TEST(FpDivFixupGfx10, BitExactModesUseRdnaModel) {
  using rocjitsu::arith::test::register_case;
  using rocjitsu::arith::test::RegisterOperand;
  using CaseCall32 = int (*)(uint64_t, uint32_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using CaseCall64 = int (*)(uint64_t, uint64_t, uint64_t, RegisterOperand<uint32_t>,
                             RegisterOperand<const uint32_t>, RegisterOperand<const uint32_t>,
                             RegisterOperand<const uint32_t>, uint32_t *);
  using Op32 = CaseCall32;
  using Op64 = CaseCall64;
  struct Case {
    Op32 w32;
    Op64 w64;
    uint64_t flags, modifiers;
    int words;
    uint32_t a[2], b[2], c[2], loose[2], exact[2], status3;
  };
  const Case cases[] = {
      {register_case<CaseCall32, rj_internal_arith_v_div_fixup_f16_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fixup_f16_w64_gfx10>,
       0,
       0,
       1,
       {0x5a5a0000},
       {0x5a5a3c00},
       {0x5a5afc2a},
       {0x5a5afe2a},
       {0x5a5afc2a},
       0x101},
      {register_case<CaseCall32, rj_internal_arith_v_div_fixup_f16_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fixup_f16_w64_gfx10>,
       RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
       RJ_INTERNAL_ARITH_ALU_OMOD_2,
       1,
       {0x5a5a83ff},
       {0x5a5a3c00},
       {0x5a5a3c00},
       {0x5a5a07fe},
       {0x5a5a0000},
       0x100},
      {register_case<CaseCall32, rj_internal_arith_v_div_fixup_f32_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fixup_f32_w64_gfx10>,
       0,
       0,
       1,
       {0},
       {0x3f800000},
       {0xff80002a},
       {0xffc0002a},
       {0xff80002a},
       0x101},
      {register_case<CaseCall32, rj_internal_arith_v_div_fixup_f64_w32_gfx10>,
       register_case<CaseCall64, rj_internal_arith_v_div_fixup_f64_w64_gfx10>,
       0,
       0,
       2,
       {0, 0},
       {0, 0x3ff00000},
       {0x2a, 0xfff00000},
       {0x2a, 0xfff80000},
       {0x2a, 0xfff00000},
       0x101},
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
            out[w][lane] = c.a[w] & 0xffff0000;
          }
          const uint32_t *a[] = {x[0][0], x[0][1]}, *b[] = {x[1][0], x[1][1]},
                         *cc[] = {x[2][0], x[2][1]};
          uint32_t *d[] = {out[0], out[1]};
          uint32_t status = 0x100;
          const uint64_t flags = cpu | semantics | c.flags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
          ASSERT_EQ(wave64 ? c.w64(flags, uint64_t(1) << 63, c.modifiers, d, a, b, cc, &status)
                           : c.w32(flags, uint32_t(1) << 31, c.modifiers, d, a, b, cc, &status),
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
