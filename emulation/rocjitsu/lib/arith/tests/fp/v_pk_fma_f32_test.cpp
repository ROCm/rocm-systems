// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Packed FP32 FMA word selection, aliasing, guest rounding and inactive lanes.

#include "common/cpu.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
// Both words reuse exactly representable inputs except the half-ULP addend.
// The expected values expose independent selectors, negations and directed rounding.
template <int Lanes, typename Function> void check(Function function, bool legacy_ieee_mode) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    {
      for (int rounding = 0; rounding < 4; ++rounding) {
        for (bool alias : {false, true}) {
          uint32_t storage[8][Lanes];
          for (int lane = 0; lane < Lanes; ++lane) {
            storage[0][lane] = 0x3f800000U;
            storage[1][lane] = 0x40000000U;
            storage[2][lane] = 0x3f800000U;
            storage[3][lane] = 0x3f000000U;
            storage[4][lane] = 0x33800000U;
            storage[5][lane] = 0x3f800000U;
            storage[6][lane] = storage[7][lane] = 0xdeadbeefU;
          }
          const uint32_t *a[] = {storage[0], storage[1]};
          const uint32_t *b[] = {storage[2], storage[3]};
          const uint32_t *c[] = {storage[4], storage[5]};
          uint32_t *d[] = {storage[alias ? 0 : 6], storage[alias ? 1 : 7]};
          const uint64_t exec_mask = 1ULL | (1ULL << (Lanes - 1));
          // The upper result reads old A.low after the lower result would overwrite it.
          const uint32_t mode = RJ_INTERNAL_ARITH_PK_HI_A_LOW | RJ_INTERNAL_ARITH_PK_NEG_HI_C;
          const uint64_t flags =
              cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | (uint64_t(rounding) << 24);
          uint32_t status = 0x12345678U;
          ASSERT_EQ(function(flags, exec_mask, mode, d, a, b, c, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x12345678U);
          for (int lane = 0; lane < Lanes; ++lane) {
            if ((exec_mask >> lane) & 1) {
              const uint32_t low = 0x3f800000U;
              EXPECT_EQ(d[0][lane], low);
              EXPECT_EQ(d[1][lane], 0xbf000000U);
            } else {
              EXPECT_EQ(d[0][lane], alias ? 0x3f800000U : 0xdeadbeefU);
              EXPECT_EQ(d[1][lane], alias ? 0x40000000U : 0xdeadbeefU);
            }
          }
        }
      }
    }
  }
  // Inherited FMA policy: old CDNA preserves signaling payloads unless IEEE is set;
  // gfx1250 always quiets. A zero-times-infinity product overrides a NaN addend.
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t ieee : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
      uint32_t a_words[2][Lanes] = {}, b_words[2][Lanes] = {}, c_words[2][Lanes] = {};
      uint32_t result[2][Lanes] = {};
      a_words[0][0] = 0x7f800123U;
      b_words[0][0] = 0x3f800000U;
      b_words[1][0] = 0x7f800000U;
      c_words[1][0] = 0x7fc00456U;
      const uint32_t *a[] = {a_words[0], a_words[1]};
      const uint32_t *b[] = {b_words[0], b_words[1]};
      const uint32_t *c[] = {c_words[0], c_words[1]};
      uint32_t *d[] = {result[0], result[1]};
      uint32_t status = 0x55U;
      const uint64_t flags =
          cpu |
          (legacy_ieee_mode ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                                  RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
                            : RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) |
          ieee;
      ASSERT_EQ(function(flags, 1, 0, d, a, b, c, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_GT(result[0][0] & 0x7fffffffU, 0x7f800000U);
      if (legacy_ieee_mode && ieee == 0) {
        EXPECT_EQ(result[0][0], 0x7f800123U);
      } else {
        EXPECT_NE(result[0][0] & 0x00400000U, 0u);
      }
      EXPECT_GT(result[1][0] & 0x7fffffffU, 0x7f800000U);
      EXPECT_EQ(status, legacy_ieee_mode ? (0x55U | RJ_INTERNAL_ARITH_EXCEPTION_INVALID) : 0x55U);
    }
    if (legacy_ieee_mode) {
      // Split INEXACT in lane 0 (low word) and sNaN INVALID in the last lane (high word) with
      // IEEE=0, and verify isolated 0 * +Inf + min_subnormal raises INVALID (0x01) without
      // INPUT_DENORM (measured on MI300X gfx942).
      uint32_t a_words[2][Lanes] = {}, b_words[2][Lanes] = {}, c_words[2][Lanes] = {};
      uint32_t result[2][Lanes] = {};
      a_words[0][0] = 0x3f7fffffU;
      b_words[0][0] = 0x00800000U;
      c_words[0][0] = 0xbf800000U;
      a_words[1][Lanes - 1] = 0x7f800123U;
      b_words[1][Lanes - 1] = 0x3f800000U;
      const uint32_t *a[] = {a_words[0], a_words[1]};
      const uint32_t *b[] = {b_words[0], b_words[1]};
      const uint32_t *c[] = {c_words[0], c_words[1]};
      uint32_t *d[] = {result[0], result[1]};
      uint32_t status = 0x40U;
      const uint64_t split_exec = 1ULL | (1ULL << (Lanes - 1));
      const uint64_t m0f0 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                            RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
      ASSERT_EQ(function(m0f0, split_exec, 0, d, a, b, c, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result[0][0], 0xbf800000U);
      EXPECT_EQ(result[1][Lanes - 1], 0x7f800123U);
      EXPECT_EQ(status, 0x61U);

      uint32_t iso_a[2][Lanes] = {}, iso_b[2][Lanes] = {}, iso_c[2][Lanes] = {};
      uint32_t iso_d[2][Lanes] = {};
      iso_b[0][0] = 0x7f800000U;
      iso_c[0][0] = 0x00000001U;
      const uint32_t *ia[] = {iso_a[0], iso_a[1]};
      const uint32_t *ib[] = {iso_b[0], iso_b[1]};
      const uint32_t *ic[] = {iso_c[0], iso_c[1]};
      uint32_t *id[] = {iso_d[0], iso_d[1]};
      status = 0U;
      ASSERT_EQ(function(m0f0 | RJ_INTERNAL_ARITH_FP_IEEE_MODE, 1, 0, id, ia, ib, ic, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(iso_d[0][0], 0xffc00000U);
      EXPECT_EQ(status, RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
    }
  }
  EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0, 0, nullptr, nullptr,
                     nullptr, nullptr, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0, 1ULL << 32, nullptr,
                     nullptr, nullptr, nullptr, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
    EXPECT_EQ(function(semantics, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr),
              legacy_ieee_mode ? RJ_INTERNAL_ARITH_SUCCESS
                               : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
  }
  if (legacy_ieee_mode) {
    EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1, 0, nullptr,
                       nullptr, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  }
}
} // namespace

TEST(PackedFmaF32, Gfx942Wave32) { check<32>(rj_internal_arith_v_pk_fma_f32_w32_gfx942, true); }
TEST(PackedFmaF32, Gfx942Wave64) { check<64>(rj_internal_arith_v_pk_fma_f32_w64_gfx942, true); }
TEST(PackedFmaF32, Gfx950Wave32) { check<32>(rj_internal_arith_v_pk_fma_f32_w32_gfx950, true); }
TEST(PackedFmaF32, Gfx950Wave64) { check<64>(rj_internal_arith_v_pk_fma_f32_w64_gfx950, true); }
TEST(PackedFmaF32, Gfx1250Wave32) { check<32>(rj_internal_arith_v_pk_fma_f32_w32_gfx1250, false); }
