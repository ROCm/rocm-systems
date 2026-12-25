// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// MI350X (gfx950) VALU FP arithmetic, packed FP, exponent/preop, and unary math contracts.

#include "common/cpu.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
constexpr uint64_t kDppQuadPerm = RJ_INTERNAL_ARITH_DPP16 |
                                  (0xb1ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                                  RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
} // namespace

TEST(ValuFpGfx950, HalfBinaryAndPackedContracts) {
  decltype(&rj_internal_arith_v_add_f16_w32_gfx950) bin32[] = {
      rj_internal_arith_v_add_f16_w32_gfx950, rj_internal_arith_v_sub_f16_w32_gfx950,
      rj_internal_arith_v_subrev_f16_w32_gfx950, rj_internal_arith_v_mul_f16_w32_gfx950};
  decltype(&rj_internal_arith_v_add_f16_w64_gfx950) bin64[] = {
      rj_internal_arith_v_add_f16_w64_gfx950, rj_internal_arith_v_sub_f16_w64_gfx950,
      rj_internal_arith_v_subrev_f16_w64_gfx950, rj_internal_arith_v_mul_f16_w64_gfx950};
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (auto semantics : rocjitsu::arith::test::semantics_modes()) {
        const bool mode3 = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
        for (int op = 0; op < 4; ++op) {
          uint32_t a[64]{}, b[64]{}, d[64]{};
          a[0] = op == 3 ? 0x0000U : 0x7c00U;
          b[0] = op == 0 ? 0xfc00U : 0x7c00U;
          a[1] = 0x7c01U;
          b[1] = 0x3c00U;
          d[0] = d[1] = 0xdeadbeefU;
          const uint32_t *pa = a, *pb = b;
          uint32_t *pd = d;
          uint32_t trap = 0x40U;
          const int rc = wave64 ? bin64[op](cpu | semantics, 3ULL, 0, pd, pa, pb, &trap)
                                : bin32[op](cpu | semantics, 3U, 0, pd, pa, pb, &trap);
          EXPECT_EQ(rc, mode3 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                              : RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(trap, 0x40U);
          if (!mode3) {
            if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
              // Fresh invalid operations emit negative qNaN (0xfe00); sNaN preserves when IEEE=0
              // (with SUBREV negating source A's sign bit).
              EXPECT_EQ(d[0] & 0xffffU, 0xfe00U);
              EXPECT_EQ(d[1] & 0xffffU, op == 2 ? 0xfc01U : 0x7c01U);
            }
            EXPECT_EQ(d[0] >> 16, 0xdeadU);
          } else {
            EXPECT_EQ(d[0], 0xdeadbeefU);
          }
        }

        // Non-prescaled SDWA on v_{add,sub,subrev,mul}_f16_gfx950 is mode-2-qualified; active SDWA
        // OMOD (IEEE=0 with FLUSH_OUTPUT_DENORMALS) and direct C-API DPP remain rejected.
        uint32_t a[64]{0x3c00U}, b[64]{0x4000U}, d[64]{0xdeadbeefU};
        const uint32_t *pa = a, *pb = b;
        uint32_t *pd = d;
        const uint64_t m2 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
        EXPECT_EQ(wave64 ? rj_internal_arith_v_mul_f16_w64_gfx950(
                               m2, 1ULL, RJ_INTERNAL_ARITH_ALU_SDWA, pd, pa, pb, nullptr)
                         : rj_internal_arith_v_mul_f16_w32_gfx950(
                               m2, 1U, RJ_INTERNAL_ARITH_ALU_SDWA, pd, pa, pb, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d[0] & 0xffffU, 0x4000U);
        EXPECT_EQ(wave64 ? rj_internal_arith_v_mul_f16_w64_gfx950(
                               m2, 1ULL, RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2,
                               pd, pa, pb, nullptr)
                         : rj_internal_arith_v_mul_f16_w32_gfx950(
                               m2, 1U, RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2,
                               pd, pa, pb, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d[0] & 0xffffU, 0x4000U); // OMOD gated off when FLUSH_OUTPUT_DENORMALS=0
        EXPECT_EQ(wave64 ? rj_internal_arith_v_mul_f16_w64_gfx950(
                               m2 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1ULL,
                               RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2, pd, pa,
                               pb, nullptr)
                         : rj_internal_arith_v_mul_f16_w32_gfx950(
                               m2 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1U,
                               RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2, pd, pa,
                               pb, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(wave64 ? rj_internal_arith_v_add_f16_w64_gfx950(
                               m2, 1ULL, RJ_INTERNAL_ARITH_ALU_SDWA, pd, pa, pb, nullptr)
                         : rj_internal_arith_v_add_f16_w32_gfx950(
                               m2, 1U, RJ_INTERNAL_ARITH_ALU_SDWA, pd, pa, pb, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d[0] & 0xffffU, 0x4200U);
        EXPECT_EQ(wave64 ? rj_internal_arith_v_add_f16_w64_gfx950(m2, 1ULL, kDppQuadPerm, pd, pa,
                                                                  pb, nullptr)
                         : rj_internal_arith_v_add_f16_w32_gfx950(m2, 1U, kDppQuadPerm, pd, pa, pb,
                                                                  nullptr),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);

        // Packed FP16 add/mul/fma/fmac: -qNaN (0xfe00) on fresh invalid, sNaN preservation at
        // IEEE=0, and unbounded-exponent tininess flushing on MUL when FLUSH_OUTPUT_DENORMALS is
        // set.
        uint32_t pk_a[64]{0x00003bffU}, pk_b[64]{0x7c000400U}, pk_c[64]{0x00007c01U};
        uint32_t pk_d[64]{0xdeadbeefU};
        const uint32_t *ppa = pk_a, *ppb = pk_b, *ppc = pk_c;
        uint32_t *ppd = pk_d;
        const uint64_t flush = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        const int pk_mul_rc =
            wave64
                ? rj_internal_arith_v_pk_mul_f16_w64_gfx950(flush, 1ULL, 0, ppd, ppa, ppb, nullptr)
                : rj_internal_arith_v_pk_mul_f16_w32_gfx950(flush, 1U, 0, ppd, ppa, ppb, nullptr);
        EXPECT_EQ(pk_mul_rc, mode3 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                   : RJ_INTERNAL_ARITH_SUCCESS);
        if (!mode3) {
          EXPECT_EQ(pk_d[0] & 0xffffU, 0x0000U);
          if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
            EXPECT_EQ(pk_d[0] >> 16, 0xfe00U);
          }
        }
        const int pk_fma_rc = wave64 ? rj_internal_arith_v_pk_fma_f16_w64_gfx950(
                                           cpu | semantics, 1ULL, 0, ppd, ppa, ppb, ppc, nullptr)
                                     : rj_internal_arith_v_pk_fma_f16_w32_gfx950(
                                           cpu | semantics, 1U, 0, ppd, ppa, ppb, ppc, nullptr);
        EXPECT_EQ(pk_fma_rc, mode3 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                   : RJ_INTERNAL_ARITH_SUCCESS);
        if (!mode3 && semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
          EXPECT_EQ(pk_d[0], 0xfe007c01U);
        }
        pk_d[0] = 0x00007c01U;
        const int pk_fmac_rc = wave64 ? rj_internal_arith_v_pk_fmac_f16_w64_gfx950(
                                            cpu | semantics, 1ULL, 0, ppd, ppa, ppb, nullptr)
                                      : rj_internal_arith_v_pk_fmac_f16_w32_gfx950(
                                            cpu | semantics, 1U, 0, ppd, ppa, ppb, nullptr);
        EXPECT_EQ(pk_fmac_rc, mode3 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                    : RJ_INTERNAL_ARITH_SUCCESS);
        if (!mode3 && semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
          EXPECT_EQ(pk_d[0], 0xfe007c01U);
        }
      }
    }
  }
}

TEST(ValuFpGfx950, MadF16AndPackedF32AndMulLegacyContracts) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      {
        // Two-step separately-rounded V_MAD_F16 vs fused FMA witness:
        // 0x3be0 * 0x3be0 = 0x3bc0 (1 - 2^-5) rounded to FP16 first, minus 0.5 (0xb800) = 0x3780
        // (whereas fused FMA retains +2^-12 and returns 0x3781). Also verify mode 3 preserves
        // trapsts (MI350X Wave 3A zero-TRAPSTS calibration).
        uint32_t a[64]{0x3be0U}, b[64]{0x3be0U}, c[64]{0xb800U}, d[64]{0xdead0000U};
        const uint32_t *pa = a, *pb = b, *pc = c;
        uint32_t *pd = d;
        for (auto mad_sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
          const uint64_t flags = cpu | mad_sem | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
          uint32_t trapsts = 0x55aa1234U;
          d[0] = 0xdead0000U;
          a[0] = 0x3be0U;
          b[0] = 0x3be0U;
          c[0] = 0xb800U;
          EXPECT_EQ(
              wave64
                  ? rj_internal_arith_v_mad_f16_w64_gfx950(flags, 1ULL, 0, pd, pa, pb, pc, &trapsts)
                  : rj_internal_arith_v_mad_f16_w32_gfx950(flags, 1U, 0, pd, pa, pb, pc, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(d[0], 0xdead3780U);
          EXPECT_EQ(trapsts, 0x55aa1234U);

          // CDNA V_MAD_LEGACY_F16 shares V_MAD_F16's IEEE invalid rule: 0 * Inf + 1.0 = -qNaN
          // (0xfe00), without raising TRAPSTS.
          a[0] = 0x8000U;
          b[0] = 0x7c00U;
          c[0] = 0x3c00U;
          EXPECT_EQ(wave64 ? rj_internal_arith_v_mad_legacy_f16_w64_gfx950(flags, 1ULL, 0, pd, pa,
                                                                           pb, pc, &trapsts)
                           : rj_internal_arith_v_mad_legacy_f16_w32_gfx950(flags, 1U, 0, pd, pa, pb,
                                                                           pc, &trapsts),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(d[0] & 0xffffU, 0xfe00U);
          EXPECT_EQ(trapsts, 0x55aa1234U);
        }

        // V_MUL_LEGACY_F32: 0 * Inf = +0, sNaN preserved when IEEE=0, DPP rejected in mode 2.
        uint32_t ml_a[64]{0x80000000U, 0x7f800123U}, ml_b[64]{0x7f800000U, 0x3f800000U};
        uint32_t ml_d[64]{0xdeadbeefU, 0xdeadbeefU};
        const uint32_t *pma = ml_a, *pmb = ml_b;
        uint32_t *pmd = ml_d;
        EXPECT_EQ(wave64 ? rj_internal_arith_v_mul_legacy_f32_w64_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 3ULL, 0, pmd,
                               pma, pmb, nullptr)
                         : rj_internal_arith_v_mul_legacy_f32_w32_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 3U, 0, pmd, pma,
                               pmb, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(ml_d[0], 0x00000000U);
        EXPECT_EQ(ml_d[1], 0x7f800123U);
        EXPECT_EQ(wave64 ? rj_internal_arith_v_mul_legacy_f32_w64_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1ULL,
                               kDppQuadPerm, pmd, pma, pmb, nullptr)
                         : rj_internal_arith_v_mul_legacy_f32_w32_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1U, kDppQuadPerm,
                               pmd, pma, pmb, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);

        // V_PK_{FMA,ADD,MUL}_F32: preserves sNaN at IEEE=0 and emits -qNaN (0xffc00000) on invalid.
        uint32_t pf_a0[64]{0x00000000U}, pf_a1[64]{0x7f800123U};
        uint32_t pf_b0[64]{0x7f800000U}, pf_b1[64]{0x3f800000U};
        uint32_t pf_c0[64]{0x3f800000U}, pf_c1[64]{0x00000000U};
        uint32_t pf_d0[64]{0xdeadbeefU}, pf_d1[64]{0xdeadbeefU};
        const uint32_t *pa64[2] = {pf_a0, pf_a1}, *pb64[2] = {pf_b0, pf_b1},
                       *pc64[2] = {pf_c0, pf_c1};
        uint32_t *pd64[2] = {pf_d0, pf_d1};
        EXPECT_EQ(wave64 ? rj_internal_arith_v_pk_fma_f32_w64_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1ULL, 0, pd64,
                               pa64, pb64, pc64, nullptr)
                         : rj_internal_arith_v_pk_fma_f32_w32_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1U, 0, pd64,
                               pa64, pb64, pc64, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(pf_d0[0], 0xffc00000U);
        EXPECT_EQ(pf_d1[0], 0x7f800123U);
        EXPECT_EQ(wave64 ? rj_internal_arith_v_pk_mul_f32_w64_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1ULL, 0, pd64,
                               pa64, pb64, nullptr)
                         : rj_internal_arith_v_pk_mul_f32_w32_gfx950(
                               cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1U, 0, pd64,
                               pa64, pb64, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(pf_d0[0], 0xffc00000U);
        EXPECT_EQ(pf_d1[0], 0x7f800123U);
      }
    }
  }
}

// MI350X V_PK_MUL_F32 output flushing near 2^-126, captured per (MODE, modifiers). Tininess is
// judged after rounding to 24 bits with an unbounded exponent: (1 - 2^-24) * 2^-126 is tiny
// although it rounds to 0x00800000, while 2^-126 * (1 - 2^-46) rounds to 2^-126 and is kept.
TEST(ValuFpGfx950, PackedMulF32FlushesTinyAfterRounding) {
  // +-(1 - 2^-24) * 2^-126, +-2^-126 exactly, (1 - 2^-24) * 2^-126 from a denormal B, a negative
  // B, and +-2^-126 * (1 - 2^-46).
  constexpr uint32_t kA[8] = {0x3f7fffffU, 0xbf7fffffU, 0x3f800000U, 0xbf800000U,
                              0x3fffffffU, 0x3f7fffffU, 0x00800001U, 0x80800001U};
  constexpr uint32_t kB[8] = {0x00800000U, 0x00800000U, 0x00800000U, 0x00800000U,
                              0x00400000U, 0x80800000U, 0x3f7ffffeU, 0x3f7ffffeU};
  struct Row {
    uint32_t mode;
    uint32_t modifiers;
    uint32_t expected[8];
  };
  constexpr uint32_t kNeg = RJ_INTERNAL_ARITH_PK_NEG_LO_A | RJ_INTERNAL_ARITH_PK_NEG_HI_B;
  constexpr uint32_t Z = 0x00000000U, NZ = 0x80000000U, M = 0x00800000U, NM = 0x80800000U;
  const Row rows[] = {
      {0x300, 0, {Z, NZ, M, NM, Z, NZ, M, NM}},
      {0x310, 0, {Z, NZ, M, NM, Z, NZ, M, NM}},
      {0x320, 0, {M, NM, M, NM, Z, NM, M, NM}},
      {0x3f0, 0, {M, NM, M, NM, M, NM, M, NM}},
      {0x301, 0, {Z, NZ, M, NM, Z, NZ, M, NZ}},
      {0x302, 0, {Z, NZ, M, NM, Z, NZ, Z, NM}},
      {0x303, 0, {Z, NZ, M, NM, Z, NZ, Z, NZ}},
      {0x300, kNeg, {NZ, Z, NM, M, NZ, Z, NM, M}},
      {0x301, kNeg, {NZ, Z, NM, M, NZ, Z, NZ, M}},
      {0x302, kNeg, {NZ, Z, NM, M, NZ, Z, NM, Z}},
      {0x300, RJ_INTERNAL_ARITH_PK_CLAMP, {Z, Z, M, Z, Z, Z, M, Z}},
      {0x3f0, RJ_INTERNAL_ARITH_PK_CLAMP, {M, Z, M, Z, M, Z, M, Z}},
  };
  // Lane L computes case L % 8 in the low word and case (L + 3) % 8 in the high word.
  uint32_t a_lo[64], a_hi[64], b_lo[64], b_hi[64];
  for (int lane = 0; lane < 64; ++lane) {
    a_lo[lane] = kA[lane % 8];
    b_lo[lane] = kB[lane % 8];
    a_hi[lane] = kA[(lane + 3) % 8];
    b_hi[lane] = kB[(lane + 3) % 8];
  }
  const uint32_t *a[] = {a_lo, a_hi}, *b[] = {b_lo, b_hi};
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (bool gfx942 : {false, true}) {
        for (auto semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
          for (const Row &row : rows) {
            const uint64_t flags =
                cpu | semantics | (uint64_t(row.mode & 3) << 24) |
                ((row.mode & 0x10) ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                ((row.mode & 0x20) ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) |
                ((row.mode & 0x200) ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                ((row.mode & 0x100) ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
            uint32_t d_lo[64], d_hi[64];
            uint32_t *d[] = {d_lo, d_hi};
            uint32_t trapsts = 0x55U;
            const auto fn64 = gfx942 ? rj_internal_arith_v_pk_mul_f32_w64_gfx942
                                     : rj_internal_arith_v_pk_mul_f32_w64_gfx950;
            const auto fn32 = gfx942 ? rj_internal_arith_v_pk_mul_f32_w32_gfx942
                                     : rj_internal_arith_v_pk_mul_f32_w32_gfx950;
            const int rc = wave64 ? fn64(flags, ~0ULL, row.modifiers, d, a, b, &trapsts)
                                  : fn32(flags, ~0U, row.modifiers, d, a, b, &trapsts);
            ASSERT_EQ(rc, RJ_INTERNAL_ARITH_SUCCESS);
            if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
                (row.mode & 0x100) || (row.modifiers & RJ_INTERNAL_ARITH_PK_CLAMP)) {
              EXPECT_EQ(trapsts, 0x55U);
            } else {
              // All rows have DX10_CLAMP=1 (0x300..0x3f0) above; verify DX10_CLAMP=0 below.
              EXPECT_EQ(trapsts, 0x55U);
            }
            for (int lane = 0; lane < (wave64 ? 64 : 32); ++lane) {
              SCOPED_TRACE(::testing::Message()
                           << "cpu=" << cpu << " wave64=" << wave64 << " gfx942=" << gfx942
                           << " semantics=" << semantics << " mode=0x" << std::hex << row.mode
                           << " modifiers=0x" << row.modifiers << std::dec << " lane=" << lane);
              EXPECT_EQ(d_lo[lane], row.expected[lane % 8]);
              EXPECT_EQ(d_hi[lane], row.expected[(lane + 3) % 8]);
            }
          }
          // Verify Mode-3 TRAPSTS 0x30 (UNDERFLOW | INEXACT) on (1 - 2^-24) * 2^-126 -> 0x00800000
          // when DX10_CLAMP = 0 (MODE 0x2f0) and suppression under PK_CLAMP on both gfx942/gfx950.
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            uint32_t d_lo[64]{}, d_hi[64]{};
            uint32_t *d[] = {d_lo, d_hi};
            uint32_t ts = 0U;
            const uint64_t m2f0 = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                  RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
            const auto fn64 = gfx942 ? rj_internal_arith_v_pk_mul_f32_w64_gfx942
                                     : rj_internal_arith_v_pk_mul_f32_w64_gfx950;
            const auto fn32 = gfx942 ? rj_internal_arith_v_pk_mul_f32_w32_gfx942
                                     : rj_internal_arith_v_pk_mul_f32_w32_gfx950;
            ASSERT_EQ(wave64 ? fn64(m2f0, 1ULL, 0, d, a, b, &ts) : fn32(m2f0, 1U, 0, d, a, b, &ts),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(d_lo[0], 0x00800000U);
            EXPECT_EQ(ts, 0x30U);
            ts = 0U;
            ASSERT_EQ(wave64 ? fn64(m2f0, 1ULL, RJ_INTERNAL_ARITH_PK_CLAMP, d, a, b, &ts)
                             : fn32(m2f0, 1U, RJ_INTERNAL_ARITH_PK_CLAMP, d, a, b, &ts),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(ts, 0U);
          }
        }
      }
    }
  }
}

// Half MAD flushes FP16 outputs regardless of MODE, so OMOD follows IEEE alone. MI350X (and
// MI100/MI210/MI300A) v_mad_f16 / v_mad_legacy_f16 / v_mac_f16 mul:2 at MODE 0x1f0 (IEEE=0,
// FP16 denormals preserved): 0x0400 * 0x3c00 + 0 -> 0x0800 and 1.0 * 1.0 + 0 -> 0x4000; at MODE
// 0x3f0 (IEEE=1) OMOD is ignored.
TEST(ValuFpGfx950, MadF16OmodIgnoresGuestHalfDenormMode) {
  using Mad32 = decltype(&rj_internal_arith_v_mad_f16_w32_gfx950);
  using Mad64 = decltype(&rj_internal_arith_v_mad_f16_w64_gfx950);
  const Mad32 mad32[] = {rj_internal_arith_v_mad_f16_w32_gfx950,
                         rj_internal_arith_v_mad_legacy_f16_w32_gfx950};
  const Mad64 mad64[] = {rj_internal_arith_v_mad_f16_w64_gfx950,
                         rj_internal_arith_v_mad_legacy_f16_w64_gfx950};
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (auto semantics : rocjitsu::arith::test::semantics_modes()) {
        for (int op = 0; op < 2; ++op) {
          for (bool ieee : {false, true}) {
            uint32_t a[64]{0x0400U, 0x3c00U}, b[64]{0x3c00U, 0x3c00U}, c[64]{};
            uint32_t d[64]{0xa5a51234U, 0xa5a51234U, 0xa5a51234U};
            const uint32_t *pa = a, *pb = b, *pc = c;
            uint32_t *pd = d;
            uint32_t trapsts = 0x40U;
            const uint64_t flags = cpu | semantics | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
            EXPECT_EQ(
                wave64
                    ? mad64[op](flags, 3ULL, RJ_INTERNAL_ARITH_ALU_OMOD_2, pd, pa, pb, pc, &trapsts)
                    : mad32[op](flags, 3U, RJ_INTERNAL_ARITH_ALU_OMOD_2, pd, pa, pb, pc, &trapsts),
                RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(d[0], ieee ? 0xa5a50400U : 0xa5a50800U) << op << " ieee=" << ieee;
            EXPECT_EQ(d[1], ieee ? 0xa5a53c00U : 0xa5a54000U) << op << " ieee=" << ieee;
            EXPECT_EQ(d[2], 0xa5a51234U);
            EXPECT_EQ(trapsts, 0x40U);
          }
        }
      }
    }
  }
}

TEST(ValuFpGfx950, LdexpTrigPreopAndUnaryMathContracts) {
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      const uint64_t m2 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
      const uint64_t m3 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t trap = 0;

      // LDEXP F16/F32/F64 preserve sNaN when MODE.IEEE=0 and quiet when MODE.IEEE=1.
      uint32_t a16[64]{0x7c01U}, b16[64]{2U}, d16[64]{0xdeadbeefU};
      const uint32_t *pa16 = a16, *pb16 = b16;
      uint32_t *pd16 = d16;
      EXPECT_EQ(wave64
                    ? rj_internal_arith_v_ldexp_f16_w64_gfx950(m2, 1ULL, 0, pd16, pa16, pb16, &trap)
                    : rj_internal_arith_v_ldexp_f16_w32_gfx950(m2, 1U, 0, pd16, pa16, pb16, &trap),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d16[0] & 0xffffU, 0x7c01U);

      uint32_t a32[64]{0x7f800123U}, b32[64]{2U}, d32[64]{0xdeadbeefU};
      const uint32_t *pa32 = a32, *pb32 = b32;
      uint32_t *pd32 = d32;
      EXPECT_EQ(wave64
                    ? rj_internal_arith_v_ldexp_f32_w64_gfx950(m2, 1ULL, 0, pd32, pa32, pb32, &trap)
                    : rj_internal_arith_v_ldexp_f32_w32_gfx950(m2, 1U, 0, pd32, pa32, pb32, &trap),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d32[0], 0x7f800123U);
      EXPECT_EQ(wave64
                    ? rj_internal_arith_v_ldexp_f32_w64_gfx950(m3, 1ULL, 0, pd32, pa32, pb32, &trap)
                    : rj_internal_arith_v_ldexp_f32_w32_gfx950(m3, 1U, 0, pd32, pa32, pb32, &trap),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);

      uint32_t a64_lo[64]{0x12345678U}, a64_hi[64]{0x7ff00000U}, seg[64]{0U};
      uint32_t d64_lo[64]{0U}, d64_hi[64]{0U};
      const uint32_t *pa64[2] = {a64_lo, a64_hi}, *pseg = seg;
      uint32_t *pd64[2] = {d64_lo, d64_hi};
      EXPECT_EQ(wave64
                    ? rj_internal_arith_v_ldexp_f64_w64_gfx950(m2, 1ULL, 0, pd64, pa64, pseg, &trap)
                    : rj_internal_arith_v_ldexp_f64_w32_gfx950(m2, 1U, 0, pd64, pa64, pseg, &trap),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d64_lo[0], 0x12345678U);
      EXPECT_EQ(d64_hi[0], 0x7ff00000U);

      // V_TRIG_PREOP_F64: mode-2 and mode-3 qualified (zero TRAPSTS on MI350X), extracts the
      // first 53-bit slice of 2/pi at +0.0, seg=0.
      a64_lo[0] = 0U;
      a64_hi[0] = 0U;
      for (uint64_t preop_flags : {m2, m3}) {
        trap = 0x13579bdfU;
        d64_lo[0] = 0U;
        d64_hi[0] = 0U;
        EXPECT_EQ(wave64 ? rj_internal_arith_v_trig_preop_f64_w64_gfx950(preop_flags, 1ULL, 0, pd64,
                                                                         pa64, pseg, &trap)
                         : rj_internal_arith_v_trig_preop_f64_w32_gfx950(preop_flags, 1U, 0, pd64,
                                                                         pa64, pseg, &trap),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d64_lo[0], 0x6dc9c882U);
        EXPECT_EQ(d64_hi[0], 0x3fe45f30U);
        EXPECT_EQ(trap, 0x13579bdfU);
      }
      a64_lo[0] = 0x12345678U;
      a64_hi[0] = 0x7ff00000U;

      // Integral unary, mantissa, and fract F16/F32 preserve sNaN when MODE.IEEE=0 in mode 2.
      decltype(&rj_internal_arith_v_trunc_f16_w32_gfx950) u16_32[] = {
          rj_internal_arith_v_trunc_f16_w32_gfx950,      rj_internal_arith_v_ceil_f16_w32_gfx950,
          rj_internal_arith_v_floor_f16_w32_gfx950,      rj_internal_arith_v_rndne_f16_w32_gfx950,
          rj_internal_arith_v_frexp_mant_f16_w32_gfx950, rj_internal_arith_v_fract_f16_w32_gfx950};
      decltype(&rj_internal_arith_v_trunc_f16_w64_gfx950) u16_64[] = {
          rj_internal_arith_v_trunc_f16_w64_gfx950,      rj_internal_arith_v_ceil_f16_w64_gfx950,
          rj_internal_arith_v_floor_f16_w64_gfx950,      rj_internal_arith_v_rndne_f16_w64_gfx950,
          rj_internal_arith_v_frexp_mant_f16_w64_gfx950, rj_internal_arith_v_fract_f16_w64_gfx950};
      decltype(&rj_internal_arith_v_trunc_f32_w32_gfx950) u32_32[] = {
          rj_internal_arith_v_trunc_f32_w32_gfx950,      rj_internal_arith_v_ceil_f32_w32_gfx950,
          rj_internal_arith_v_floor_f32_w32_gfx950,      rj_internal_arith_v_rndne_f32_w32_gfx950,
          rj_internal_arith_v_frexp_mant_f32_w32_gfx950, rj_internal_arith_v_fract_f32_w32_gfx950};
      decltype(&rj_internal_arith_v_trunc_f32_w64_gfx950) u32_64[] = {
          rj_internal_arith_v_trunc_f32_w64_gfx950,      rj_internal_arith_v_ceil_f32_w64_gfx950,
          rj_internal_arith_v_floor_f32_w64_gfx950,      rj_internal_arith_v_rndne_f32_w64_gfx950,
          rj_internal_arith_v_frexp_mant_f32_w64_gfx950, rj_internal_arith_v_fract_f32_w64_gfx950};
      for (int i = 0; i < 6; ++i) {
        d16[0] = 0xdead0000U;
        d32[0] = 0xdeadbeefU;
        EXPECT_EQ(wave64 ? u16_64[i](m2, 1ULL, 0, pd16, pa16, &trap)
                         : u16_32[i](m2, 1U, 0, pd16, pa16, &trap),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d16[0], 0xdead7c01U);
        EXPECT_EQ(wave64 ? u32_64[i](m2, 1ULL, 0, pd32, pa32, &trap)
                         : u32_32[i](m2, 1U, 0, pd32, pa32, &trap),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d32[0], 0x7f800123U);
      }

      // Cross-CPU regression: V_FREXP_MANT_F32 with MODE.IEEE=0, output-denormal flushing, and OMOD
      // x2 preserves signaling NaN (0x7f800123) across baseline, AVX2, AVX-512, and Zen 4 in both
      // mode 2 across Wave32 and Wave64.
      {
        const uint64_t f_omod = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        d32[0] = 0xdeadbeefU;
        EXPECT_EQ(wave64 ? rj_internal_arith_v_frexp_mant_f32_w64_gfx950(
                               f_omod, 1ULL, RJ_INTERNAL_ARITH_ALU_OMOD_2, pd32, pa32, &trap)
                         : rj_internal_arith_v_frexp_mant_f32_w32_gfx950(
                               f_omod, 1U, RJ_INTERNAL_ARITH_ALU_OMOD_2, pd32, pa32, &trap),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d32[0], 0x7f800123U);
      }
    }
  }
}

namespace {
using F64Unary32 = decltype(&rj_internal_arith_v_ceil_f64_w32_gfx950);
using F64Unary64 = decltype(&rj_internal_arith_v_ceil_f64_w64_gfx950);
using F64Binary32 = decltype(&rj_internal_arith_v_add_f64_w32_gfx950);
using F64Binary64 = decltype(&rj_internal_arith_v_add_f64_w64_gfx950);
using F64Fma32 = decltype(&rj_internal_arith_v_fma_f64_w32_gfx950);
using F64Fma64 = decltype(&rj_internal_arith_v_fma_f64_w64_gfx950);

// Lane 0 is active and lane 1 inactive. D starts as C, so FMAC accumulates C.
struct F64Lanes {
  uint32_t a[2][64]{}, b[2][64]{}, c[2][64]{}, d[2][64]{};
  const uint32_t *pa[2] = {a[0], a[1]}, *pb[2] = {b[0], b[1]}, *pc[2] = {c[0], c[1]};
  uint32_t *pd[2] = {d[0], d[1]};
  uint32_t trap = 0x40U;

  F64Lanes(uint64_t x, uint64_t y, uint64_t z) {
    for (int word = 0; word < 2; ++word) {
      a[word][0] = uint32_t(x >> (32 * word));
      b[word][0] = uint32_t(y >> (32 * word));
      c[word][0] = d[word][0] = uint32_t(z >> (32 * word));
      d[word][1] = 0xdeadbeefU;
    }
  }
  // Lane-0 result; the inactive lane and the trap status must be untouched.
  uint64_t result() const {
    EXPECT_EQ(d[0][1], 0xdeadbeefU);
    EXPECT_EQ(d[1][1], 0xdeadbeefU);
    EXPECT_EQ(trap, 0x40U);
    return uint64_t(d[0][0]) | (uint64_t(d[1][0]) << 32);
  }
};

// The gfx942 and gfx950 FP64 core entries: TRUNC, CEIL, RNDNE, FLOOR, FRACT, FREXP_MANT;
// ADD, MUL, FMAC; FMA.
struct CdnaF64Entries {
  F64Unary32 unary32[6];
  F64Unary64 unary64[6];
  F64Binary32 binary32[3];
  F64Binary64 binary64[3];
  F64Fma32 fma32;
  F64Fma64 fma64;
};

const CdnaF64Entries kCdnaF64[] = {
    {{rj_internal_arith_v_trunc_f64_w32_gfx942, rj_internal_arith_v_ceil_f64_w32_gfx942,
      rj_internal_arith_v_rndne_f64_w32_gfx942, rj_internal_arith_v_floor_f64_w32_gfx942,
      rj_internal_arith_v_fract_f64_w32_gfx942, rj_internal_arith_v_frexp_mant_f64_w32_gfx942},
     {rj_internal_arith_v_trunc_f64_w64_gfx942, rj_internal_arith_v_ceil_f64_w64_gfx942,
      rj_internal_arith_v_rndne_f64_w64_gfx942, rj_internal_arith_v_floor_f64_w64_gfx942,
      rj_internal_arith_v_fract_f64_w64_gfx942, rj_internal_arith_v_frexp_mant_f64_w64_gfx942},
     {rj_internal_arith_v_add_f64_w32_gfx942, rj_internal_arith_v_mul_f64_w32_gfx942,
      rj_internal_arith_v_fmac_f64_w32_gfx942},
     {rj_internal_arith_v_add_f64_w64_gfx942, rj_internal_arith_v_mul_f64_w64_gfx942,
      rj_internal_arith_v_fmac_f64_w64_gfx942},
     rj_internal_arith_v_fma_f64_w32_gfx942,
     rj_internal_arith_v_fma_f64_w64_gfx942},
    {{rj_internal_arith_v_trunc_f64_w32_gfx950, rj_internal_arith_v_ceil_f64_w32_gfx950,
      rj_internal_arith_v_rndne_f64_w32_gfx950, rj_internal_arith_v_floor_f64_w32_gfx950,
      rj_internal_arith_v_fract_f64_w32_gfx950, rj_internal_arith_v_frexp_mant_f64_w32_gfx950},
     {rj_internal_arith_v_trunc_f64_w64_gfx950, rj_internal_arith_v_ceil_f64_w64_gfx950,
      rj_internal_arith_v_rndne_f64_w64_gfx950, rj_internal_arith_v_floor_f64_w64_gfx950,
      rj_internal_arith_v_fract_f64_w64_gfx950, rj_internal_arith_v_frexp_mant_f64_w64_gfx950},
     {rj_internal_arith_v_add_f64_w32_gfx950, rj_internal_arith_v_mul_f64_w32_gfx950,
      rj_internal_arith_v_fmac_f64_w32_gfx950},
     {rj_internal_arith_v_add_f64_w64_gfx950, rj_internal_arith_v_mul_f64_w64_gfx950,
      rj_internal_arith_v_fmac_f64_w64_gfx950},
     rj_internal_arith_v_fma_f64_w32_gfx950,
     rj_internal_arith_v_fma_f64_w64_gfx950},
};

uint64_t run_unary(F64Unary32 w32, F64Unary64 w64, bool wave64, uint64_t flags, uint64_t a) {
  F64Lanes r(a, 0, 0);
  EXPECT_EQ(wave64 ? w64(flags, 1ULL, 0, r.pd, r.pa, &r.trap)
                   : w32(flags, 1U, 0, r.pd, r.pa, &r.trap),
            RJ_INTERNAL_ARITH_SUCCESS);
  return r.result();
}

uint64_t run_binary(F64Binary32 w32, F64Binary64 w64, bool wave64, uint64_t flags, uint64_t a,
                    uint64_t b, uint64_t accumulator, uint64_t modifiers = 0) {
  F64Lanes r(a, b, accumulator);
  EXPECT_EQ(wave64 ? w64(flags, 1ULL, modifiers, r.pd, r.pa, r.pb, &r.trap)
                   : w32(flags, 1U, modifiers, r.pd, r.pa, r.pb, &r.trap),
            RJ_INTERNAL_ARITH_SUCCESS);
  return r.result();
}

uint64_t run_fma(F64Fma32 w32, F64Fma64 w64, bool wave64, uint64_t flags, uint64_t a, uint64_t b,
                 uint64_t c, uint64_t modifiers = 0) {
  F64Lanes r(a, b, c);
  EXPECT_EQ(wave64 ? w64(flags, 1ULL, modifiers, r.pd, r.pa, r.pb, r.pc, &r.trap)
                   : w32(flags, 1U, modifiers, r.pd, r.pa, r.pb, r.pc, &r.trap),
            RJ_INTERNAL_ARITH_SUCCESS);
  return r.result();
}

constexpr uint64_t kF64One = 0x3ff0000000000000ULL;
constexpr uint64_t kF64MinNormal = 0x0010000000000000ULL;
constexpr uint64_t kF64BelowOne = 0x3fefffffffffffffULL;
constexpr uint64_t kF64MaxSubnormal = 0x000fffffffffffffULL;
} // namespace

// MI350X FP-status rows 3 and 4: with MODE.IEEE clear, V_{ADD,MUL,FMA,FMAC,CEIL,FRACT}_F64 keep a
// signaling NaN source (0x7ff00000_00000001 stays signaling); with IEEE set they quiet it. The
// gfx942 cores share this model, and so do TRUNC, RNDNE, FLOOR and FREXP_MANT. RCP, RSQ and SQRT
// also keep it on MI350X.
TEST(ValuFpGfx950, F64SignalingNanFollowsIeeeMode) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          for (uint64_t snan : {0x7ff0000000000001ULL, 0xfff0000000000005ULL}) {
            const uint64_t flags = cpu | semantics | ieee;
            const uint64_t expected = ieee ? snan | 0x0008000000000000ULL : snan;
            for (const CdnaF64Entries &e : kCdnaF64) {
              for (int i = 0; i < 6; ++i) {
                EXPECT_EQ(run_unary(e.unary32[i], e.unary64[i], wave64, flags, snan), expected)
                    << "unary " << i << " cpu " << cpu << " wave64 " << wave64;
              }
              for (int i = 0; i < 3; ++i) {
                EXPECT_EQ(run_binary(e.binary32[i], e.binary64[i], wave64, flags, snan, kF64One, 0),
                          expected)
                    << "binary " << i << " cpu " << cpu << " wave64 " << wave64;
              }
              EXPECT_EQ(run_fma(e.fma32, e.fma64, wave64, flags, snan, kF64One, 0), expected)
                  << "fma cpu " << cpu << " wave64 " << wave64;
            }
            const F64Unary32 trans32[] = {rj_internal_arith_v_rcp_f64_w32_gfx950,
                                          rj_internal_arith_v_rsq_f64_w32_gfx950,
                                          rj_internal_arith_v_sqrt_f64_w32_gfx950};
            const F64Unary64 trans64[] = {rj_internal_arith_v_rcp_f64_w64_gfx950,
                                          rj_internal_arith_v_rsq_f64_w64_gfx950,
                                          rj_internal_arith_v_sqrt_f64_w64_gfx950};
            for (int i = 0; i < 3; ++i) {
              EXPECT_EQ(run_unary(trans32[i], trans64[i], wave64, flags, snan), expected)
                  << "trans " << i << " cpu " << cpu << " wave64 " << wave64;
            }
            // MI300A/MI300X keeps sNaN at IEEE=0 in V_{RCP,RSQ,SQRT}_F64 across best effort and
            // strict semantics.
            const F64Unary32 gfx942_trans32[] = {rj_internal_arith_v_rcp_f64_w32_gfx942,
                                                 rj_internal_arith_v_rsq_f64_w32_gfx942,
                                                 rj_internal_arith_v_sqrt_f64_w32_gfx942};
            const F64Unary64 gfx942_trans64[] = {rj_internal_arith_v_rcp_f64_w64_gfx942,
                                                 rj_internal_arith_v_rsq_f64_w64_gfx942,
                                                 rj_internal_arith_v_sqrt_f64_w64_gfx942};
            for (int i = 0; i < 3; ++i) {
              EXPECT_EQ(run_unary(gfx942_trans32[i], gfx942_trans64[i], wave64, flags, snan),
                        expected)
                  << "gfx942 trans " << i << " cpu " << cpu << " wave64 " << wave64;
            }
          }
        }
      }
    }
  }
}

// MI350X FP-status row 21: 0x3fefffff_ffffffff * 0x00100000_00000000 is tiny after rounding.
// V_{MUL,FMA,FMAC}_F64 return 0 whenever FP64 output denormals are flushed (MODE d00, d11, d30,
// IEEE set or clear), the smallest normal under RNE/RUP with denormals kept, and
// 0x000fffff_ffffffff under RDN/RTZ. gfx1250 keeps its round-then-flush policy.
TEST(ValuFpGfx950, F64TinyProductFlushesWithOutputDenormals) {
  constexpr uint64_t kRounding[] = {0, RJ_INTERNAL_ARITH_FP_ROUND_UP,
                                    RJ_INTERNAL_ARITH_FP_ROUND_DOWN,
                                    RJ_INTERNAL_ARITH_FP_ROUND_ZERO};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          for (uint64_t denorm : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                  RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
            for (uint64_t rounding : kRounding) {
              const uint64_t flags = cpu | semantics | ieee | denorm | rounding;
              const uint64_t expected = (denorm & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ? 0
                                        : rounding == 0 || rounding == RJ_INTERNAL_ARITH_FP_ROUND_UP
                                            ? kF64MinNormal
                                            : kF64MaxSubnormal;
              for (const CdnaF64Entries &e : kCdnaF64) {
                // MUL and FMAC (D = +0).
                for (int i = 1; i < 3; ++i) {
                  EXPECT_EQ(run_binary(e.binary32[i], e.binary64[i], wave64, flags, kF64BelowOne,
                                       kF64MinNormal, 0),
                            expected)
                      << "binary " << i << " cpu " << cpu << " flags " << std::hex << flags;
                }
                EXPECT_EQ(run_fma(e.fma32, e.fma64, wave64, flags, kF64BelowOne, kF64MinNormal, 0),
                          expected)
                    << "fma cpu " << cpu << " flags " << std::hex << flags;
              }
            }
          }
        }
      }
    }
    // The same product plus FMA's C or FMAC's initial D = 0x00000000_00000001 sums to
    // 2^-1022 + 2^-1075, above the smallest normal before rounding, so it is not tiny and RNE
    // returns the smallest normal even when FP64 outputs flush.
    for (bool wave64 : {false, true}) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          for (uint64_t denorm : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
            const uint64_t flags = cpu | semantics | ieee | denorm;
            for (const CdnaF64Entries &e : kCdnaF64) {
              EXPECT_EQ(run_binary(e.binary32[2], e.binary64[2], wave64, flags, kF64BelowOne,
                                   kF64MinNormal, 1),
                        kF64MinNormal)
                  << "fmac cpu " << cpu << " wave64 " << wave64 << " flags " << std::hex << flags;
              EXPECT_EQ(run_fma(e.fma32, e.fma64, wave64, flags, kF64BelowOne, kF64MinNormal, 1),
                        kF64MinNormal)
                  << "fma cpu " << cpu << " wave64 " << wave64 << " flags " << std::hex << flags;
            }
          }
        }
      }
    }
    // gfx1250 rounds before flushing, so RNE rescues the smallest normal under output flushing.
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
    for (bool wave64 : {false, true}) {
      EXPECT_EQ(run_binary(rj_internal_arith_v_mul_f64_w32_gfx1250,
                           rj_internal_arith_v_mul_f64_w64_gfx1250, wave64, flags, kF64BelowOne,
                           kF64MinNormal, 0),
                kF64MinNormal);
      EXPECT_EQ(run_fma(rj_internal_arith_v_fma_f64_w32_gfx1250,
                        rj_internal_arith_v_fma_f64_w64_gfx1250, wave64, flags, kF64BelowOne,
                        kF64MinNormal, 0),
                kF64MinNormal);
    }
    EXPECT_EQ(run_binary(rj_internal_arith_v_fmac_f64_w32_gfx1250, nullptr, false, flags,
                         kF64BelowOne, kF64MinNormal, 0),
              kF64MinNormal);
  }
}

// MI300X and MI210 corpus (v_fma_f64 / v_fmac_f64 div:2, MODE 0x000/0x050/0x100/0x150 and their
// directed roundings): with IEEE clear and FP64 output flushing, DIV:2 of a nonzero FMA result
// below 2^-1021 flushes to a zero of the result's sign, judged before rounding. -1.0 * 2^-1022 + 0
// returns 0x80000000_00000000, and -1.0 * 2^-1022 + -0x000fffff_ffffffff (0x801fffff_ffffffff
// before OMOD; input denormals kept) also returns -0 rather than the rounded smallest normal. A
// result that is already zero, here -0 * 1.0 + -0, still returns +0.
TEST(ValuFpGfx950, F64FmaDiv2FlushKeepsSign) {
  constexpr uint64_t kNegOne = 0xbff0000000000000ULL, kNegZero = 0x8000000000000000ULL;
  constexpr uint64_t kNegMaxSubnormal = 0x800fffffffffffffULL;
  constexpr uint64_t kRounding[] = {0, RJ_INTERNAL_ARITH_FP_ROUND_UP,
                                    RJ_INTERNAL_ARITH_FP_ROUND_DOWN,
                                    RJ_INTERNAL_ARITH_FP_ROUND_ZERO};
  struct Case {
    uint64_t a, b, c, expected;
    bool keeps_input_denormals;
  };
  const Case cases[] = {
      {kNegOne, kF64MinNormal, 0, kNegZero, false},
      {kF64MinNormal, kNegOne, kNegZero, kNegZero, false},
      {kF64One, kF64MinNormal, 0, 0, false},
      {kNegOne, kF64MinNormal, kNegMaxSubnormal, kNegZero, true},
      {kNegOne, kNegMaxSubnormal, kF64MinNormal, 0, true},
      {kNegZero, kF64One, kNegZero, 0, false},
      // Either side of the -0 range: -1.0 * 2^-1023 + 0 is already subnormal (input denormals
      // kept) and returns +0; -1.0 * 2^-1021 + 0 halves exactly to the smallest normal.
      {kNegOne, 0x0008000000000000ULL, 0, 0, true},
      {kNegOne, 0x0020000000000000ULL, 0, 0x8010000000000000ULL, false},
  };
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool wave64 : {false, true}) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
        for (uint64_t rounding : kRounding) {
          for (const Case &t : cases) {
            const uint64_t flags =
                cpu | semantics | rounding | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                (t.keeps_input_denormals ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS);
            for (const CdnaF64Entries &e : kCdnaF64) {
              EXPECT_EQ(run_fma(e.fma32, e.fma64, wave64, flags, t.a, t.b, t.c,
                                RJ_INTERNAL_ARITH_ALU_OMOD_HALF),
                        t.expected)
                  << "fma cpu " << cpu << " flags " << std::hex << flags << " a " << t.a;
              EXPECT_EQ(run_binary(e.binary32[2], e.binary64[2], wave64, flags, t.a, t.b, t.c,
                                   RJ_INTERNAL_ARITH_ALU_OMOD_HALF),
                        t.expected)
                  << "fmac cpu " << cpu << " flags " << std::hex << flags << " a " << t.a;
            }
          }
        }
      }
    }
  }
}
