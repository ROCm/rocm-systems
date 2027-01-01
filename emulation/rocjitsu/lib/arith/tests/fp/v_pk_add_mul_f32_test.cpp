// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Packed FP32 binary arithmetic: guest rounding, post-round flushing, and aliases.

#include "common/cpu.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
// The product just below minimum normal distinguishes unbounded-exponent tininess
// (gfx942/gfx950) from post-round loose flushing (gfx1250).
template <int Lanes, bool Multiply, bool Exact = true, typename Function>
void check(Function function) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    // Loose and fallback-permitted modes retain selectors/signs while allowing
    // native rounding. Use exactly representable values to isolate that contract.
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
      uint32_t a_words[2][Lanes] = {}, b_words[2][Lanes] = {}, output[2][Lanes] = {};
      a_words[0][0] = 0x40000000U;
      a_words[1][0] = 0x40400000U;
      b_words[0][0] = 0x40800000U;
      b_words[1][0] = 0x40a00000U;
      const uint32_t *a[] = {a_words[0], a_words[1]};
      const uint32_t *b[] = {b_words[0], b_words[1]};
      uint32_t *d[] = {output[0], output[1]};
      const uint32_t mode = RJ_INTERNAL_ARITH_PK_LO_A_HIGH | RJ_INTERNAL_ARITH_PK_NEG_LO_B |
                            RJ_INTERNAL_ARITH_PK_HI_B_LOW;
      ASSERT_EQ(function(cpu | semantics, 1, mode, d, a, b, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(output[0][0], Multiply ? 0xc1400000U : 0xbf800000U);
      EXPECT_EQ(output[1][0], Multiply ? 0x41400000U : 0x40e00000U);
    }
    for (int rounding = 0; rounding < 4; ++rounding) {
      for (bool flush : {false, true}) {
        static constexpr uint64_t kSemantics[] = {
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
        };
        for (size_t sem_idx = 0; sem_idx < (Exact ? 3U : 1U); ++sem_idx) {
          const uint64_t semantics = kSemantics[sem_idx];
          uint32_t values[4][Lanes];
          for (int lane = 0; lane < Lanes; ++lane) {
            values[0][lane] = Multiply ? 0x3f800001U : 0x3f800000U;
            values[1][lane] = 0x00800000U;
            values[2][lane] = Multiply ? 0x3f800001U : 0x33800000U;
            values[3][lane] = Multiply ? 0x3f7fffffU : 0x80000001U;
          }
          const uint32_t *a[] = {values[0], values[1]};
          const uint32_t *b[] = {values[2], values[3]};
          uint32_t *d[] = {values[0], values[1]};
          const uint64_t exec_mask = 1ULL | (1ULL << (Lanes - 1));
          const uint64_t flags = cpu | semantics | (uint64_t(rounding) << 24) |
                                 (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                                 (Exact ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
          uint32_t status = 0x55U;
          ASSERT_EQ(function(flags, exec_mask, 0, d, a, b, &status), RJ_INTERNAL_ARITH_SUCCESS);
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            const uint32_t expected_causes =
                Multiply
                    ? (RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT)
                    : (RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM |
                       RJ_INTERNAL_ARITH_EXCEPTION_INEXACT |
                       (flush ? RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW : 0U));
            EXPECT_EQ(status, 0x55U | expected_causes);
          } else {
            EXPECT_EQ(status, 0x55U);
          }
          const uint32_t low = (Exact && rounding == 1) ? (Multiply ? 0x3f800003U : 0x3f800001U)
                                                        : (Multiply ? 0x3f800002U : 0x3f800000U);
          uint32_t high = 0;
          if constexpr (Multiply) {
            high = Exact ? (flush ? 0U : (rounding <= 1 ? 0x00800000U : 0x007fffffU)) : 0x00800000U;
          } else {
            high = flush ? 0U : 0x007fffffU;
          }
          for (int lane = 0; lane < Lanes; ++lane) {
            if ((exec_mask >> lane) & 1) {
              EXPECT_EQ(d[0][lane], low);
              EXPECT_EQ(d[1][lane], high);
            } else {
              EXPECT_EQ(d[0][lane], Multiply ? 0x3f800001U : 0x3f800000U);
              EXPECT_EQ(d[1][lane], 0x00800000U);
            }
          }
        }
      }
    }
    if constexpr (Exact) {
      // Split distinct causes across lane 0 (low word INEXACT / UNDERFLOW|INEXACT) and the last
      // lane (high word sNaN INVALID with IEEE=0) so skipping lanes 32-63 on Wave64 fails.
      uint32_t a_words[2][Lanes] = {}, b_words[2][Lanes] = {}, out_words[2][Lanes] = {};
      a_words[0][0] = 0x3f7fffffU;
      b_words[0][0] = 0x00800000U;
      a_words[1][Lanes - 1] = 0x7f800123U;
      b_words[1][Lanes - 1] = 0x3f800000U;
      const uint32_t *a[] = {a_words[0], a_words[1]};
      const uint32_t *b[] = {b_words[0], b_words[1]};
      uint32_t *d[] = {out_words[0], out_words[1]};
      const uint64_t exec_mask = 1ULL | (1ULL << (Lanes - 1));
      const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                             RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
      uint32_t status = 0x40U;
      ASSERT_EQ(function(flags, exec_mask, 0, d, a, b, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(out_words[0][0], Multiply ? 0x00800000U : 0x3f7fffffU);
      EXPECT_EQ(out_words[1][0], 0x00000000U);
      EXPECT_EQ(out_words[0][Lanes - 1], 0x00000000U);
      EXPECT_EQ(out_words[1][Lanes - 1], 0x7f800123U);
      EXPECT_EQ(status, Multiply ? 0x71U : 0x61U);
    }
  }
  EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0, 0, nullptr, nullptr,
                     nullptr, nullptr),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0,
                     RJ_INTERNAL_ARITH_PK_NEG_LO_C, nullptr, nullptr, nullptr, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  if constexpr (Exact) {
    EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 0, 0, nullptr,
                       nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1, 0, nullptr,
                       nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  } else {
    EXPECT_EQ(function(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 0, 0, nullptr, nullptr,
                       nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
  }
}
} // namespace

TEST(PackedAddMulF32, AddGfx942Wave32) {
  check<32, false>(rj_internal_arith_v_pk_add_f32_w32_gfx942);
}
TEST(PackedAddMulF32, AddGfx942Wave64) {
  check<64, false>(rj_internal_arith_v_pk_add_f32_w64_gfx942);
}
TEST(PackedAddMulF32, AddGfx950Wave32) {
  check<32, false>(rj_internal_arith_v_pk_add_f32_w32_gfx950);
}
TEST(PackedAddMulF32, AddGfx950Wave64) {
  check<64, false>(rj_internal_arith_v_pk_add_f32_w64_gfx950);
}
TEST(PackedAddMulF32, AddGfx1250Wave32) {
  check<32, false, false>(rj_internal_arith_v_pk_add_f32_w32_gfx1250);
}
TEST(PackedAddMulF32, MulGfx942Wave32) {
  check<32, true>(rj_internal_arith_v_pk_mul_f32_w32_gfx942);
}
TEST(PackedAddMulF32, MulGfx942Wave64) {
  check<64, true>(rj_internal_arith_v_pk_mul_f32_w64_gfx942);
}
TEST(PackedAddMulF32, MulGfx950Wave32) {
  check<32, true>(rj_internal_arith_v_pk_mul_f32_w32_gfx950);
}
TEST(PackedAddMulF32, MulGfx950Wave64) {
  check<64, true>(rj_internal_arith_v_pk_mul_f32_w64_gfx950);
}
TEST(PackedAddMulF32, MulGfx1250Wave32) {
  check<32, true, false>(rj_internal_arith_v_pk_mul_f32_w32_gfx1250);
}
