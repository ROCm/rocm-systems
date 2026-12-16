// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compact gfx1150 scalar FP witnesses: inherited IEEE policy, status and qualification.
#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/half_reference.h"
#include "rj_arith/detail/rj_arith_scalar.h"
#include <algorithm>
#include <bit>
#include <gtest/gtest.h>
#include <random>

namespace {
using Binary = int (*)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t *);
using Unary = int (*)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t *);
using Ternary = int (*)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t *);
constexpr uint32_t kInitialFpStatus = 0x100;

// The legacy DX10 clamp gate silences status in either strict numerical policy.
template <typename Call>
void check_dx10_numeric(Call call, uint32_t expected_result, uint32_t initial_result = 0xdeadbeef) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      uint32_t result = initial_result, status = kInitialFpStatus;
      EXPECT_EQ(call(cpu | semantics, &result, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, expected_result);
      EXPECT_EQ(status, kInitialFpStatus);
    }
  }
}

// Exact normal results and one signaling-NaN witness distinguish old and new selection.
TEST(Gfx1150ScalarFp, Binary) {
  struct Case {
    Binary call;
    bool half;
    int result;
    bool selection;
  };
  const Case cases[] = {
      {rj_internal_arith_s_add_f16_gfx1150, true, 3, false},
      {rj_internal_arith_s_sub_f16_gfx1150, true, 1, false},
      {rj_internal_arith_s_mul_f16_gfx1150, true, 2, false},
      {rj_internal_arith_s_min_f16_gfx1150, true, 1, true},
      {rj_internal_arith_s_max_f16_gfx1150, true, 2, true},
      {rj_internal_arith_s_add_f32_gfx1150, false, 3, false},
      {rj_internal_arith_s_sub_f32_gfx1150, false, 1, false},
      {rj_internal_arith_s_mul_f32_gfx1150, false, 2, false},
      {rj_internal_arith_s_min_f32_gfx1150, false, 1, true},
      {rj_internal_arith_s_max_f32_gfx1150, false, 2, true},
  };
  for (const auto &test : cases) {
    const uint32_t one = test.half ? 0x3c00 : 0x3f800000;
    const uint32_t two = test.half ? 0x4000 : 0x40000000;
    const uint32_t snan = test.half ? 0x7c11 : 0x7f800123;
    const uint32_t quiet = test.half ? 0x200 : 0x400000;
    for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT}) {
        uint32_t result = 0, status = kInitialFpStatus;
        ASSERT_EQ(test.call(cpu | semantics, 0, &result, two, one, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(result, test.result == 1   ? one
                          : test.result == 2 ? two
                          : test.half        ? 0x4200
                                             : 0x40400000);
        EXPECT_EQ(status, kInitialFpStatus);
      }
      for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        uint32_t result = 0, status = kInitialFpStatus;
        ASSERT_EQ(test.call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                                RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                            0, &result, snan, one, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(result, test.selection && !ieee ? one : snan | (ieee ? quiet : 0));
        EXPECT_EQ(status, kInitialFpStatus | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
      }
    }
    // Finite, nearest-even arithmetic has the inherited ordinary IEEE result.
    // Fully specified engine/high bits keep input generation independent of the STL.
    std::minstd_rand random;
    for (int sample = 0; sample < 32; ++sample) {
      const uint32_t a = test.half ? 0x3800U | (random() >> 21) : 0x3f000000U | (random() >> 8);
      const uint32_t b = test.half ? 0x3800U | (random() >> 21) : 0x3f000000U | (random() >> 8);
      const double x = test.half ? rocjitsu::arith::test::half_value(a) : std::bit_cast<float>(a);
      const double y = test.half ? rocjitsu::arith::test::half_value(b) : std::bit_cast<float>(b);
      const double exact = test.selection     ? (test.result == 1 ? std::min(x, y) : std::max(x, y))
                           : test.result == 3 ? x + y
                           : test.result == 1 ? x - y
                                              : x * y;
      const uint32_t expected = test.half ? rocjitsu::arith::test::half_bits(exact)
                                          : std::bit_cast<uint32_t>(float(exact));
      uint32_t result = 0, status = kInitialFpStatus;
      ASSERT_EQ(
          test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0, &result, a, b, &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, expected);
      ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 0, &result, a, b, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      const float actual = test.half ? float(rocjitsu::arith::test::half_value(result))
                                     : std::bit_cast<float>(result);
      const float reference = test.half ? float(rocjitsu::arith::test::half_value(expected))
                                        : std::bit_cast<float>(expected);
      rocjitsu::arith::test::expect_f32(std::bit_cast<uint32_t>(actual), reference,
                                        RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, /*atol=*/1e-7f,
                                        /*rtol=*/1e-6f);
    }
    const uint32_t expected_two_one = test.result == 1   ? one
                                      : test.result == 2 ? two
                                      : test.half        ? 0x4200
                                                         : 0x40400000;
    check_dx10_numeric([&](auto flags, auto result,
                           auto status) { return test.call(flags, 0, result, two, one, status); },
                       expected_two_one);
  }
}

// Integral rounding shares its finite algorithm but only IEEE mode quiets old NaNs.
TEST(Gfx1150ScalarFp, Round) {
  struct Case {
    Unary call;
    bool half;
    int result;
  };
  const Case cases[] = {
      {rj_internal_arith_s_ceil_f16_gfx1150, true, 2},
      {rj_internal_arith_s_floor_f16_gfx1150, true, 1},
      {rj_internal_arith_s_trunc_f16_gfx1150, true, 1},
      {rj_internal_arith_s_rndne_f16_gfx1150, true, 2},
      {rj_internal_arith_s_ceil_f32_gfx1150, false, 2},
      {rj_internal_arith_s_floor_f32_gfx1150, false, 1},
      {rj_internal_arith_s_trunc_f32_gfx1150, false, 1},
      {rj_internal_arith_s_rndne_f32_gfx1150, false, 2},
  };
  for (const auto &test : cases) {
    const uint32_t input = test.half ? 0x3e00 : 0x3fc00000;
    const uint32_t one = test.half ? 0x3c00 : 0x3f800000;
    const uint32_t two = test.half ? 0x4000 : 0x40000000;
    const uint32_t snan = test.half ? 0x7c11 : 0x7f800123;
    for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
      uint32_t result = 0, status = kInitialFpStatus;
      ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                          0, &result, input, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, test.result == 1 ? one : two);
      EXPECT_EQ(status, kInitialFpStatus);
      ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                          0, &result, snan, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, snan | (ieee ? (test.half ? 0x200U : 0x400000U) : 0));
      EXPECT_EQ(status, kInitialFpStatus | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
    }
    check_dx10_numeric([&](auto flags, auto result,
                           auto status) { return test.call(flags, 0, result, input, status); },
                       test.result == 1 ? one : two);
  }
}

// FMA/FMAC retain accumulator versus literal operand ordering and IEEE NaNs.
TEST(Gfx1150ScalarFp, Fma) {
  struct Case {
    Ternary call;
    bool half;
    bool accumulator;
  };
  const Case cases[] = {
      {[](auto f, auto m, auto d, auto a, auto b, auto, auto status) {
         return rj_internal_arith_s_fmac_f16_gfx1150(f, m, d, a, b, status);
       },
       true, true},
      {[](auto f, auto m, auto d, auto a, auto b, auto, auto status) {
         return rj_internal_arith_s_fmac_f32_gfx1150(f, m, d, a, b, status);
       },
       false, true},
      {rj_internal_arith_s_fmaak_f32_gfx1150, false, false},
      {rj_internal_arith_s_fmamk_f32_gfx1150, false, false},
  };
  for (const auto &test : cases) {
    const uint32_t one = test.half ? 0x3c00 : 0x3f800000;
    const uint32_t two = test.half ? 0x4000 : 0x40000000;
    const uint32_t snan = test.half ? 0x7c11 : 0x7f800123;
    for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
      uint32_t result = one, status = kInitialFpStatus;
      ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                          0, &result, one, one, one, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, two);
      result = snan;
      ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                              RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee,
                          0, &result, one, one, snan, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, snan | (ieee ? (test.half ? 0x200U : 0x400000U) : 0));
      EXPECT_EQ(status, kInitialFpStatus | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
    }
    if (test.half) {
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          uint32_t result = snan, status = kInitialFpStatus;
          ASSERT_EQ(test.call(semantics | ieee, 0, &result, one, one, snan, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(result, snan | (ieee ? 0x200U : 0));
          // Invalid multiplication overrides the accumulator's signaling NaN.
          for (uint32_t zero : {0U, 1U}) {
            const uint64_t flush = zero ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0;
            for (bool swap : {false, true}) {
              result = snan;
              status = kInitialFpStatus;
              ASSERT_EQ(test.call(semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | ieee | flush, 0,
                                  &result, swap ? 0x7c00U : zero, swap ? zero : 0x7c00U, snan,
                                  &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(result, 0xfe00U);
              EXPECT_EQ(
                  status,
                  kInitialFpStatus |
                      (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                           ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID
                           : 0));
            }
          }
        }
      }
    }
    check_dx10_numeric(
        [&](auto flags, auto result, auto status) {
          return test.call(flags, 0, result, one, one, one, status);
        },
        two, test.accumulator ? one : 0xdeadbeefU);
  }
}

// Conversion goldens cover both directions, the high-half carrier and packed RTZ causes.
TEST(Gfx1150ScalarFp, Conversion) {
  struct Case {
    Unary call;
    uint32_t input, result;
  };
  const Case cases[] = {
      {rj_internal_arith_s_cvt_f32_i32_gfx1150, 0x3, 0x40400000},
      {rj_internal_arith_s_cvt_f32_u32_gfx1150, 0x3, 0x40400000},
      {rj_internal_arith_s_cvt_i32_f32_gfx1150, 0x40400000, 0x3},
      {rj_internal_arith_s_cvt_u32_f32_gfx1150, 0x40400000, 0x3},
      {rj_internal_arith_s_cvt_f16_f32_gfx1150, 0x40400000, 0x4200},
      {rj_internal_arith_s_cvt_f32_f16_gfx1150, 0x4200, 0x40400000},
      {rj_internal_arith_s_cvt_hi_f32_f16_gfx1150, 0x4200a55a, 0x40400000},
  };
  // The gfx1201 SALU cause proxy suppresses finite fractional INEXACT.
  for (auto call : {rj_internal_arith_s_cvt_i32_f32, rj_internal_arith_s_cvt_i32_f32_gfx1150}) {
    const uint64_t flags =
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
        (call == rj_internal_arith_s_cvt_i32_f32_gfx1150 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
    uint32_t result = 0, status = kInitialFpStatus;
    ASSERT_EQ(call(flags, 0, &result, 0x3fc00000, &status), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(result, 1U);
    EXPECT_EQ(status, kInitialFpStatus);
    status = kInitialFpStatus;
    ASSERT_EQ(call(flags, 0, &result, 0x7f800000, &status), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, kInitialFpStatus | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
  }
  for (const auto &test : cases) {
    uint32_t result = 0, status = kInitialFpStatus;
    ASSERT_EQ(test.call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0, &result, test.input,
                        &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(result, test.result);
    EXPECT_EQ(status, kInitialFpStatus);
    check_dx10_numeric([&](auto flags, auto output,
                           auto causes) { return test.call(flags, 0, output, test.input, causes); },
                       test.result);
  }
  uint32_t result = 0, status = kInitialFpStatus;
  ASSERT_EQ(rj_internal_arith_s_cvt_pk_rtz_f16_f32_gfx1150(
                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                    RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                0, &result, 0x3f800001, 0x40000000, &status),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(result, 0x40003c00U);
  EXPECT_EQ(status, kInitialFpStatus);
  check_dx10_numeric(
      [&](auto flags, auto output, auto causes) {
        return rj_internal_arith_s_cvt_pk_rtz_f16_f32_gfx1150(flags, 0, output, 0x3f800001,
                                                              0x40000000, causes);
      },
      0x40003c00U);
}

TEST(Gfx1150ScalarFp, CompareGateAndAbi) {
  for (const auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto gate : {uint64_t(0), RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
      uint32_t result = 8, status = kInitialFpStatus;
      ASSERT_EQ(rj_internal_arith_s_cmp_u_f32_gfx1150(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | gate, 0,
                    &result, 0x7f800111, 0x3f800000, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(result, 1U);
      EXPECT_EQ(status, kInitialFpStatus | (gate ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID : 0));
    }
    uint32_t result = 8, status = kInitialFpStatus;
    ASSERT_EQ(rj_internal_arith_s_cmp_eq_f16_gfx1150(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                  0, &result, 1, 1, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(result, 8U);
    EXPECT_EQ(rj_internal_arith_s_cmp_eq_f16_gfx1150(cpu, 1, &result, 1, 1, &status),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(result, 8U);
    EXPECT_EQ(status, kInitialFpStatus);
  }
}

// All four directed modes retain the inherited numerical result with the DX10 gate closed.
TEST(Gfx1150ScalarFp, DirectedRoundingMode2AndMode3) {
  struct RoundingCase {
    uint64_t mode;
    uint32_t add_f32, neg_add_f32;
    uint32_t add_f16;
    uint32_t fma_f32;
    uint32_t cvt_f16;
  };
  const RoundingCase cases[] = {
      {0ULL, 0x3f800000U, 0xbf800000U, 0x3c00U, 0x3f800000U, 0x3c00U},
      {RJ_INTERNAL_ARITH_FP_ROUND_UP, 0x3f800001U, 0xbf800000U, 0x3c01U, 0x3f800001U, 0x3c01U},
      {RJ_INTERNAL_ARITH_FP_ROUND_DOWN, 0x3f800000U, 0xbf800001U, 0x3c00U, 0x3f800000U, 0x3c00U},
      {RJ_INTERNAL_ARITH_FP_ROUND_ZERO, 0x3f800000U, 0xbf800000U, 0x3c00U, 0x3f800000U, 0x3c00U},
  };
  for (const auto &rc : cases) {
    // 1.0f + 2^-25, -1.0f + (-2^-25), and 1.0h + 2^-12.
    check_dx10_numeric(
        [&](auto flags, auto out, auto status) {
          return rj_internal_arith_s_add_f32_gfx1150(flags | rc.mode, 0, out, 0x3f800000U,
                                                     0x33000000U, status);
        },
        rc.add_f32);
    check_dx10_numeric(
        [&](auto flags, auto out, auto status) {
          return rj_internal_arith_s_add_f32_gfx1150(flags | rc.mode, 0, out, 0xbf800000U,
                                                     0xb3000000U, status);
        },
        rc.neg_add_f32);
    check_dx10_numeric(
        [&](auto flags, auto out, auto status) {
          return rj_internal_arith_s_add_f16_gfx1150(flags | rc.mode, 0, out, 0x3c00U, 0x0c00U,
                                                     status);
        },
        rc.add_f16);
    check_dx10_numeric(
        [&](auto flags, auto out, auto status) {
          return rj_internal_arith_s_fmaak_f32_gfx1150(flags | rc.mode, 0, out, 0x3f800000U,
                                                       0x3f800000U, 0x33000000U, status);
        },
        rc.fma_f32);
    check_dx10_numeric(
        [&](auto flags, auto out, auto status) {
          return rj_internal_arith_s_cvt_f16_f32_gfx1150(flags | rc.mode, 0, out, 0x3f800001U,
                                                         status);
        },
        rc.cvt_f16);
  }
}
} // namespace
