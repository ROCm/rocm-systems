// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/cpu.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>

namespace {
constexpr uint64_t levels[] = {
    RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT,
    RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS};
constexpr uint32_t sentinel = 0xdeadbeef;
constexpr uint32_t sticky = 0x80000000;

// Distinct encoded NaNs in both operand orders distinguish quieting from payload selection.
TEST(ArithmeticGuarantees, PackedMinimumNaNs) {
  uint32_t a[32]{}, b[32]{}, c[32]{}, d[32]{};
  a[0] = b[1] = 0xfc21fc21;
  b[0] = a[1] = 0x7e137e13;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto level : levels) {
      for (bool strict : {false, true}) {
        const auto flags = cpu | level | (strict ? RJ_INTERNAL_ARITH_STRICT : 0);
        SCOPED_TRACE(flags);
        for (bool gfx950 : {false, true}) {
          auto minimum = gfx950 ? rj_internal_arith_v_pk_minimum3_f16_w32_gfx950
                                : rj_internal_arith_v_pk_minimum3_f16_w32;
          d[0] = d[1] = d[2] = sentinel;
          uint32_t status = sticky;
          const int error = minimum(flags, 3, 0, d, a, b, c, &status);
          const int expected = strict && !gfx950 && level == levels[3]
                                   ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                               : strict && !gfx950 && level == levels[2]
                                   ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                                   : RJ_INTERNAL_ARITH_SUCCESS;
          ASSERT_EQ(error, expected);
          EXPECT_EQ(status, sticky);
          EXPECT_EQ(d[2], sentinel);
          for (int lane = 0; lane < 2; ++lane) {
            if (error) {
              EXPECT_EQ(d[lane], sentinel);
            } else if (gfx950 && level >= levels[2]) {
              EXPECT_EQ(d[lane], a[lane] | 0x02000200u);
            } else if (level >= levels[1]) {
              EXPECT_EQ(d[lane] & 0x7e007e00u, 0x7e007e00u);
            }
          }
        }
      }
    }
  }
}

TEST(ArithmeticGuarantees, LooseOnlyAndStatusApplicability) {
  uint32_t a[32]{}, b[32]{}, c[32]{}, d[32]{};
  // Each exact result lies between two FP32 values, with RTZ choosing the lower one.
  struct BinaryCase {
    decltype(&rj_internal_arith_v_add_f32_w32_gfx1250) run;
    uint32_t x, y, rtz;
  };
  constexpr BinaryCase cases[] = {
      {rj_internal_arith_v_add_f32_w32_gfx1250, 0x3f800000, 0x33c00000, 0x3f800000},
      {rj_internal_arith_v_sub_f32_w32_gfx1250, 0x3f800000, 0xb3c00000, 0x3f800000},
      {rj_internal_arith_v_subrev_f32_w32_gfx1250, 0xb3c00000, 0x3f800000, 0x3f800000},
      {rj_internal_arith_v_mul_f32_w32_gfx1250, 0x3f800001, 0x3fc00000, 0x3fc00001},
  };
  for (auto level : levels) {
    for (bool strict : {false, true}) {
      const auto flags = level | (strict ? RJ_INTERNAL_ARITH_STRICT : 0);
      SCOPED_TRACE(flags);
      uint32_t status = sticky;
      const int expected = !strict || level == levels[0] ? RJ_INTERNAL_ARITH_SUCCESS
                           : level == levels[3] ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                                : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
      for (const auto &sample : cases) {
        d[0] = sentinel;
        a[0] = sample.x;
        b[0] = sample.y;
        const int error =
            sample.run(flags | RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 1, 0, d, a, b, &status);
        EXPECT_EQ(error, expected);
        EXPECT_EQ(d[0], expected ? sentinel : sample.rtz + (level == levels[0]));
        EXPECT_EQ(status, sticky);
      }
      EXPECT_EQ(rj_internal_arith_v_add_nc_u32_w32(flags, 1, 0, d, a, b), 0);
      EXPECT_EQ(d[0], a[0] + b[0]);

      a[0] = 0;
      b[0] = 0x7f800000;
      ASSERT_EQ(rj_internal_arith_v_fma_f32_w32_gfx12(flags, 1, 0, d, a, b, c, &status), 0);
      EXPECT_EQ(status, sticky | (level == levels[3] ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0));
    }
  }
}
} // namespace
