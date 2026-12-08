// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CDNA accumulating and literal FP64 FMA forms share directed-rounding goldens.
#include "common/cpu.h"
#include "common/semantics.h"
#include "fp/fp64_impl.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>
#include <utility>

namespace {

// Check the low/high VGPR mapping, masked stores and target semantics support.
template <int Lanes, bool Exact = false, typename Call> void check_variant(Call call) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        uint32_t av[2][Lanes]{}, bv[2][Lanes]{}, dv[2][Lanes]{};
        for (int lane = 0; lane < Lanes; ++lane) {
          av[1][lane] = 0x3ff00000U; // 1
          bv[1][lane] = 0x3ca00000U; // 2^-53, halfway to the next number above 1.
          dv[0][lane] = 0x12345678U;
          dv[1][lane] = 0x9abcdef0U;
        }
        const uint32_t *a[] = {av[0], av[1]}, *b[] = {bv[0], bv[1]};
        uint32_t *d[] = {dv[0], dv[1]};
        uint32_t status = 0x1234;
        const int result = call(cpu | semantics | (uint64_t(rounding) << 24),
                                Mask(1) << (Lanes - 1), d, a, b, &status);
        if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
          EXPECT_EQ(result, RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
          continue;
        }
        if (!Exact && semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
          EXPECT_EQ(result, RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          continue;
        }
        ASSERT_EQ(result, RJ_ARITH_SUCCESS);
        // Loose may retain host nearest rounding; other modes retain the guest result.
        rocjitsu::arith::test::expect_fp(
            uint64_t(dv[0][Lanes - 1]) | (uint64_t(dv[1][Lanes - 1]) << 32),
            0x3ff0000000000000ULL | (rounding == 1 ? 1U : 0U), 64, semantics,
            /*atol=*/0, /*rtol=*/1e-15);
        EXPECT_EQ(status, 0x1234U);
        for (int lane = 0; lane < Lanes - 1; ++lane) {
          EXPECT_EQ(dv[0][lane], 0x12345678U);
          EXPECT_EQ(dv[1][lane], 0x9abcdef0U);
        }
      }
    }
  }
}

// Seed the implicit accumulator only in active lanes, retaining inactive sentinels.
template <int Lanes, typename Call> auto accumulating(Call call) {
  return [call](uint64_t flags, auto mask, uint32_t *const *d, const uint32_t *const *a,
                const uint32_t *const *b, uint32_t *status) {
    for (int lane = 0; lane < Lanes; ++lane) {
      if ((mask >> lane) & 1) {
        d[0][lane] = b[0][lane];
        d[1][lane] = b[1][lane];
      }
    }
    return call(flags, mask, 0, d, a, a, status);
  };
}
// D may be a multiplicand; rejected accumulator modifiers leave it untouched.
template <int Lanes, typename Call> void check_accumulator_alias(Call call) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    uint32_t words[2][Lanes]{};
    for (int lane = 0; lane < Lanes; ++lane) {
      words[1][lane] = 0x3ff00000U;
    }
    uint32_t *d[] = {words[0], words[1]};
    const uint32_t *a[] = {words[0], words[1]};
    uint32_t state = 0;
    const uint64_t flags = cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY;
    ASSERT_EQ(call(flags, Mask(1), RJ_ARITH_ALU_ABS_C, d, a, a, &state),
              RJ_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(words[1][0], 0x3ff00000U);
    ASSERT_EQ(call(flags, Mask(1), 0, d, a, a, &state), RJ_ARITH_SUCCESS);
    EXPECT_EQ(words[0][0], 0U);
    EXPECT_EQ(words[1][0], 0x40000000U);
    EXPECT_EQ(words[1][1], 0x3ff00000U);
  }
}
// The inherited CDNA FMAC rounds before flushing: rounding can rescue the
// smallest normal from a product just below it, unlike the gfx12 tiny-product rule.
template <int Lanes, typename Call> void check_min_normal(Call call) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      uint32_t av[2][Lanes]{}, bv[2][Lanes]{}, dv[2][Lanes]{};
      av[1][0] = 0x00100000U;
      bv[0][0] = 0xffffffffU;
      bv[1][0] = 0x3fefffffU;
      const uint32_t *a[] = {av[0], av[1]}, *b[] = {bv[0], bv[1]};
      uint32_t *d[] = {dv[0], dv[1]};
      uint32_t status = 0;
      ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                         (uint64_t(rounding) << 24),
                     1, 0, d, a, b, &status),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(dv[0][0], 0U);
      EXPECT_EQ(dv[1][0], rounding < 2 ? 0x00100000U : 0U);
    }
  }
}
} // namespace

TEST(FpFmacF64W32Gfx942, Arithmetic) {
  check_variant<32, true>(accumulating<32>(rj_arith_v_fmac_f64_w32_gfx942));
  check_accumulator_alias<32>(rj_arith_v_fmac_f64_w32_gfx942);
  check_min_normal<32>(rj_arith_v_fmac_f64_w32_gfx942);
}
TEST(FpFmacF64W64Gfx942, Arithmetic) {
  check_variant<64, true>(accumulating<64>(rj_arith_v_fmac_f64_w64_gfx942));
  check_accumulator_alias<64>(rj_arith_v_fmac_f64_w64_gfx942);
  check_min_normal<64>(rj_arith_v_fmac_f64_w64_gfx942);
}
TEST(FpFmacF64W32Gfx950, Arithmetic) {
  check_variant<32, true>(accumulating<32>(rj_arith_v_fmac_f64_w32_gfx950));
  check_accumulator_alias<32>(rj_arith_v_fmac_f64_w32_gfx950);
  check_min_normal<32>(rj_arith_v_fmac_f64_w32_gfx950);
}
TEST(FpFmacF64W64Gfx950, Arithmetic) {
  check_variant<64, true>(accumulating<64>(rj_arith_v_fmac_f64_w64_gfx950));
  check_accumulator_alias<64>(rj_arith_v_fmac_f64_w64_gfx950);
  check_min_normal<64>(rj_arith_v_fmac_f64_w64_gfx950);
}
TEST(FpFmacF64W32Gfx1250, Arithmetic) {
  check_variant<32>(accumulating<32>(rj_arith_v_fmac_f64_w32_gfx1250));
  check_accumulator_alias<32>(rj_arith_v_fmac_f64_w32_gfx1250);
  check_min_normal<32>(rj_arith_v_fmac_f64_w32_gfx1250);
}
TEST(FpFmamkF64W32Gfx1250, Arithmetic) {
  check_variant<32>([](auto flags, auto mask, auto d, auto a, auto b, auto status) {
    return rj_arith_v_fmamk_f64_w32_gfx1250(flags, mask, 0, d, a, 0x3ff0000000000000ULL, b, status);
  });
}
TEST(FpFmaakF64W32Gfx1250, Arithmetic) {
  check_variant<32>([](auto flags, auto mask, auto d, auto a, auto, auto status) {
    return rj_arith_v_fmaak_f64_w32_gfx1250(flags, mask, 0, d, a, a, 0x3ca0000000000000ULL, status);
  });
}

// All CDNA product forms share round-then-flush at the normal/subnormal boundary.
TEST(FpF64Cdna, ProductRoundThenFlush) {
  check_min_normal<32>(rj_arith_v_mul_f64_w32_gfx942);
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[32]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_arith_v_fma_f64_w32_gfx942(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<32>(rj_arith_v_mul_f64_w32_gfx1250);
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[32]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_arith_v_fma_f64_w32_gfx1250(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<64>(rj_arith_v_mul_f64_w64_gfx942);
  check_min_normal<64>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[64]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_arith_v_fma_f64_w64_gfx942(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<64>(rj_arith_v_mul_f64_w64_gfx1250);
  check_min_normal<64>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[64]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_arith_v_fma_f64_w64_gfx1250(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto, auto status) {
    const uint32_t zeros[32]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_arith_v_fmamk_f64_w32_gfx1250(flags, mask, mode, d, a, 0x3fefffffffffffffULL, c,
                                            status);
  });
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    return rj_arith_v_fmaak_f64_w32_gfx1250(flags, mask, mode, d, a, b, 0, status);
  });
}

// gfx942 and gfx950 FP64 entry points accept mode 2 against MI300X and MI350X captures.
TEST(FpF64Cdna, ExactAndLooseOnlyQualification) {
  using Unary32 = decltype(&rj_arith_v_trunc_f64_w32_gfx942);
  using Unary64 = decltype(&rj_arith_v_trunc_f64_w64_gfx942);
  using Binary32 = decltype(&rj_arith_v_add_f64_w32_gfx942);
  using Binary64 = decltype(&rj_arith_v_add_f64_w64_gfx942);
  const Unary32 unary_942_w32[] = {
      rj_arith_v_trunc_f64_w32_gfx942, rj_arith_v_ceil_f64_w32_gfx942,
      rj_arith_v_rndne_f64_w32_gfx942, rj_arith_v_floor_f64_w32_gfx942,
      rj_arith_v_fract_f64_w32_gfx942, rj_arith_v_frexp_mant_f64_w32_gfx942};
  const Unary64 unary_942_w64[] = {
      rj_arith_v_trunc_f64_w64_gfx942, rj_arith_v_ceil_f64_w64_gfx942,
      rj_arith_v_rndne_f64_w64_gfx942, rj_arith_v_floor_f64_w64_gfx942,
      rj_arith_v_fract_f64_w64_gfx942, rj_arith_v_frexp_mant_f64_w64_gfx942};
  const Unary32 unary_950_w32[] = {
      rj_arith_v_trunc_f64_w32_gfx950, rj_arith_v_ceil_f64_w32_gfx950,
      rj_arith_v_rndne_f64_w32_gfx950, rj_arith_v_floor_f64_w32_gfx950,
      rj_arith_v_fract_f64_w32_gfx950, rj_arith_v_frexp_mant_f64_w32_gfx950};
  const Unary64 unary_950_w64[] = {
      rj_arith_v_trunc_f64_w64_gfx950, rj_arith_v_ceil_f64_w64_gfx950,
      rj_arith_v_rndne_f64_w64_gfx950, rj_arith_v_floor_f64_w64_gfx950,
      rj_arith_v_fract_f64_w64_gfx950, rj_arith_v_frexp_mant_f64_w64_gfx950};
  const Binary32 binary_942_w32[] = {rj_arith_v_add_f64_w32_gfx942, rj_arith_v_mul_f64_w32_gfx942,
                                     rj_arith_v_fmac_f64_w32_gfx942};
  const Binary64 binary_942_w64[] = {rj_arith_v_add_f64_w64_gfx942, rj_arith_v_mul_f64_w64_gfx942,
                                     rj_arith_v_fmac_f64_w64_gfx942};
  const Binary32 binary_950_w32[] = {rj_arith_v_add_f64_w32_gfx950, rj_arith_v_mul_f64_w32_gfx950,
                                     rj_arith_v_fmac_f64_w32_gfx950};
  const Binary64 binary_950_w64[] = {rj_arith_v_add_f64_w64_gfx950, rj_arith_v_mul_f64_w64_gfx950,
                                     rj_arith_v_fmac_f64_w64_gfx950};

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      const int expected_942 = semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                                   ? RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                   : RJ_ARITH_SUCCESS;
      const int expected_950 = expected_942;
      uint32_t av[2][64]{}, bv[2][64]{}, cv[2][64]{}, dv[2][64]{};
      av[1][0] = 0x3ff80000U;
      bv[1][0] = 0x40000000U;
      cv[1][0] = 0x3fe00000U;
      const uint32_t *a[] = {av[0], av[1]}, *b[] = {bv[0], bv[1]}, *c[] = {cv[0], cv[1]};
      uint32_t *d[] = {dv[0], dv[1]};
      uint32_t status = 0x55;
      for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(unary_942_w32[i](cpu | semantics, 1U, 0, d, a, &status), expected_942);
        EXPECT_EQ(unary_942_w64[i](cpu | semantics, 1ULL, 0, d, a, &status), expected_942);
        EXPECT_EQ(unary_950_w32[i](cpu | semantics, 1U, 0, d, a, &status), expected_950);
        EXPECT_EQ(unary_950_w64[i](cpu | semantics, 1ULL, 0, d, a, &status), expected_950);
      }
      for (int i = 0; i < 3; ++i) {
        dv[1][0] = 0x3fe00000U;
        EXPECT_EQ(binary_942_w32[i](cpu | semantics, 1U, 0, d, a, b, &status), expected_942);
        dv[1][0] = 0x3fe00000U;
        EXPECT_EQ(binary_942_w64[i](cpu | semantics, 1ULL, 0, d, a, b, &status), expected_942);
        dv[1][0] = 0x3fe00000U;
        EXPECT_EQ(binary_950_w32[i](cpu | semantics, 1U, 0, d, a, b, &status), expected_950);
        dv[1][0] = 0x3fe00000U;
        EXPECT_EQ(binary_950_w64[i](cpu | semantics, 1ULL, 0, d, a, b, &status), expected_950);
      }
      EXPECT_EQ(rj_arith_v_fma_f64_w32_gfx942(cpu | semantics, 1U, 0, d, a, b, c, &status),
                expected_942);
      EXPECT_EQ(rj_arith_v_fma_f64_w64_gfx942(cpu | semantics, 1ULL, 0, d, a, b, c, &status),
                expected_942);
      EXPECT_EQ(rj_arith_v_fma_f64_w32_gfx950(cpu | semantics, 1U, 0, d, a, b, c, &status),
                expected_950);
      EXPECT_EQ(rj_arith_v_fma_f64_w64_gfx950(cpu | semantics, 1ULL, 0, d, a, b, c, &status),
                expected_950);
      EXPECT_EQ(status, 0x55U);
    }
  }
}

// MI300X (2026-11-24) captures: invalid-operation results when no source is NaN (+Inf + -Inf,
// 0 * +-Inf, Fract(+-Inf)) produce canonical negative qNaN 0xfff8000000000000 across all CPU paths,
// while incoming NaNs keep their quieted payload and sign.
TEST(FpF64Cdna, InvalidOpCanonicalNegativeNan) {
  using rocjitsu::arith::as_double;
  using rocjitsu::arith::double_bits;
  using rocjitsu::arith::fp64_nan_priority;

  constexpr uint64_t kPosCanonQnan = 0x7ff8000000000000ULL;
  constexpr uint64_t kNegQnan = 0xfff8000000000000ULL;
  constexpr uint64_t kPosInf = 0x7ff0000000000000ULL;
  constexpr uint64_t kNegInf = 0xfff0000000000000ULL;
  constexpr uint64_t kOne = 0x3ff0000000000000ULL;
  constexpr uint64_t kPosSnan = 0x7ff0000012345678ULL;
  constexpr uint64_t kPosQnan = 0x7ff8000012345678ULL;

  // Exercise fp64_nan_priority directly with a synthetic +qNaN host result so the
  // canonical -qNaN fallback is verified on x86-64 too (where hardware +Inf + -Inf
  // already yields 0xfff8000000000000).
  EXPECT_EQ(double_bits(fp64_nan_priority<false>(as_double(kPosCanonQnan), as_double(kPosInf),
                                                 as_double(kNegInf))),
            kNegQnan);
  EXPECT_EQ(
      double_bits(fp64_nan_priority<false>(as_double(kPosCanonQnan), 0.0, as_double(kPosInf))),
      kNegQnan);
  EXPECT_EQ(double_bits(fp64_nan_priority<true>(as_double(kPosCanonQnan), as_double(kOne),
                                                as_double(kPosInf), as_double(kNegInf))),
            kNegQnan);
  EXPECT_EQ(double_bits(fp64_nan_priority<true>(as_double(kPosCanonQnan), 0.0, as_double(kPosInf),
                                                as_double(kPosSnan))),
            kNegQnan);
  EXPECT_EQ(double_bits(fp64_nan_priority<false>(as_double(kNegQnan), as_double(kPosSnan),
                                                 as_double(kNegInf), 0.0, true)),
            kPosQnan);
  EXPECT_EQ(double_bits(fp64_nan_priority<false>(as_double(kNegQnan), as_double(kPosSnan),
                                                 as_double(kNegInf), 0.0, false)),
            kPosSnan);

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::hardware_semantics()) {
      for (uint64_t ieee : {uint64_t(0), RJ_ARITH_FP_IEEE_MODE}) {
        const uint64_t flags = cpu | semantics | ieee;
        uint32_t av[2][64]{}, bv[2][64]{}, cv[2][64]{}, dv[2][64]{};
        const uint32_t *a[] = {av[0], av[1]}, *b[] = {bv[0], bv[1]}, *c[] = {cv[0], cv[1]};
        uint32_t *d[] = {dv[0], dv[1]};
        auto set = [](uint32_t v[2][64], uint64_t bits) {
          v[0][0] = uint32_t(bits);
          v[1][0] = uint32_t(bits >> 32);
        };
        auto get = [&]() { return uint64_t(dv[0][0]) | (uint64_t(dv[1][0]) << 32); };

        set(av, kPosInf);
        set(bv, kNegInf);
        ASSERT_EQ(rj_arith_v_add_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr), RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        ASSERT_EQ(rj_arith_v_add_f64_w64_gfx942(flags, 1ULL, 0, d, a, b, nullptr),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);

        set(av, 0);
        set(bv, kPosInf);
        ASSERT_EQ(rj_arith_v_mul_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr), RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(cv, kOne);
        ASSERT_EQ(rj_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(cv, kPosSnan);
        ASSERT_EQ(rj_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(av, kOne);
        set(bv, kOne);
        ASSERT_EQ(rj_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kPosQnan);

        set(av, 0);
        set(bv, kPosInf);
        set(dv, kOne);
        ASSERT_EQ(rj_arith_v_fmac_f64_w64_gfx942(flags, 1ULL, 0, d, a, b, nullptr),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);

        for (uint64_t inf : {kPosInf, kNegInf}) {
          set(av, inf);
          ASSERT_EQ(rj_arith_v_fract_f64_w32_gfx942(flags, 1U, 0, d, a, nullptr), RJ_ARITH_SUCCESS);
          EXPECT_EQ(get(), kNegQnan);
          ASSERT_EQ(rj_arith_v_fract_f64_w64_gfx942(flags, 1ULL, 0, d, a, nullptr),
                    RJ_ARITH_SUCCESS);
          EXPECT_EQ(get(), kNegQnan);
        }
        set(av, kPosSnan);
        ASSERT_EQ(rj_arith_v_fract_f64_w32_gfx942(flags, 1U, 0, d, a, nullptr), RJ_ARITH_SUCCESS);
        EXPECT_EQ(get(), kPosQnan);
      }
    }
  }
}

TEST(FpF64Rdna, TininessAtMinimumNormalAndSeededFlags) {
  constexpr uint64_t below_one = 0x3fefffffffffffffULL;
  constexpr uint64_t smallest_normal = 0x0010000000000000ULL;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    uint32_t words[8][64]{};
    uint32_t *d[] = {words[6], words[7]};
    const uint32_t *a[] = {words[0], words[1]}, *b[] = {words[2], words[3]};
    const uint32_t *c[] = {words[4], words[5]};
    words[0][63] = uint32_t(below_one);
    words[1][63] = uint32_t(below_one >> 32);
    words[3][63] = uint32_t(smallest_normal >> 32);
    words[6][0] = 0xdeadbeef;
    for (auto semantics :
         {RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
      uint32_t status = 0x80000001u;
      ASSERT_EQ(rj_arith_v_fma_f64_w64_gfx12(cpu | semantics, 1ULL << 63, 0, d, a, b, c, &status),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(words[7][63], uint32_t(smallest_normal >> 32));
      EXPECT_EQ(words[6][63], 0u);
      EXPECT_EQ(words[6][0], 0xdeadbeefu);
      EXPECT_EQ(status, 0x80000031u);
    }
  }
}

// One active lane per cause, so another lane's flags cannot hide a missed cause. Inactive lanes
// hold a signaling NaN that would raise INVALID if classified. Each case runs at every CPU level;
// x86-64-v4 settles ordinary inexact lanes with the AVX-512 screen before the scalar classifier.
TEST(FpF64Rdna, SingleLaneArithmeticCausesAtEachCpuLevel) {
  enum Op { Add, Mul, Fma };
  struct Case {
    Op op;
    uint64_t a, b, c;
    uint32_t causes;
  };
  constexpr uint64_t one = 0x3ff0000000000000ULL, max = 0x7fefffffffffffffULL;
  constexpr uint64_t min_normal = 0x0010000000000000ULL, inf = 0x7ff0000000000000ULL;
  constexpr uint32_t inv = RJ_ARITH_EXCEPTION_INVALID, den = RJ_ARITH_EXCEPTION_INPUT_DENORM;
  constexpr uint32_t ovf = RJ_ARITH_EXCEPTION_OVERFLOW, unf = RJ_ARITH_EXCEPTION_UNDERFLOW;
  constexpr uint32_t inx = RJ_ARITH_EXCEPTION_INEXACT;
  const Case cases[] = {
      {Add, one, 0x4000000000000000ULL, 0, 0},                     // 1 + 2
      {Add, one, 0x3c30000000000000ULL, 0, inx},                   // 1 + 2^-60
      {Add, max, max, 0, ovf | inx},                               // max + max
      {Add, inf, inf | 1ULL << 63, 0, inv},                        // inf - inf
      {Add, 0x0008000000000000ULL, 0x0008000000000000ULL, 0, den}, // exact subnormal sum
      {Add, 0x0018000000000000ULL, 0x8010000000000000ULL, 0, 0},   // exact subnormal difference
      {Add, one, 1, 0, den | inx},                               // 1 + 2^-1074 has a normal result
      {Mul, 0x4008000000000000ULL, 0x3fe0000000000000ULL, 0, 0}, // 3 * 0.5
      {Mul, 0x3ff0000000000001ULL, 0x3ff0000000000001ULL, 0, inx},
      {Mul, max, 0x4000000000000000ULL, 0, ovf | inx}, // max * 2
      {Mul, 0x0010000000000001ULL, 0x3fe0000000000000ULL, 0, unf | inx},
      {Mul, 0, inf, 0, inv},
      {Mul, 1, one, 0, den},
      {Mul, 0x0008000000000000ULL, 0x4010000000000000ULL, 0, den}, // 2^-1023 * 4
      {Fma, 0x4000000000000000ULL, 0x4008000000000000ULL, one, 0}, // 2 * 3 + 1
      {Fma, one, one, 0x3c30000000000000ULL, inx},
      {Fma, max, one, max, ovf | inx},
      {Fma, 0x3fefffffffffffffULL, min_normal, 0, unf | inx},
      {Fma, inf, one, inf | 1ULL << 63, inv},
      {Fma, 1, one, 0, den},
      {Fma, one, one, 1, den | inx},
  };
  using Call = int (*)(uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                       const uint32_t *const *, const uint32_t *const *, uint32_t *);
  struct Entry {
    const char *name;
    int lanes;
    uint64_t fp;
    Call call[3];
  };
  const uint64_t pre_gfx12 = RJ_ARITH_FP_DX10_CLAMP_OFF;
  const Entry entries[] = {
      {"gfx12_w32",
       32,
       0,
       {[](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_add_f64_w32_gfx12(f, uint32_t(e), 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_mul_f64_w32_gfx12(f, uint32_t(e), 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *c, uint32_t *s) {
          return rj_arith_v_fma_f64_w32_gfx12(f, uint32_t(e), 0, d, a, b, c, s);
        }}},
      {"gfx12_w64",
       64,
       0,
       {[](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_add_f64_w64_gfx12(f, e, 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_mul_f64_w64_gfx12(f, e, 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *c,
           uint32_t *s) { return rj_arith_v_fma_f64_w64_gfx12(f, e, 0, d, a, b, c, s); }}},
      {"gfx11_w32",
       32,
       pre_gfx12,
       {[](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_add_f64_w32(f, uint32_t(e), 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_mul_f64_w32(f, uint32_t(e), 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *c,
           uint32_t *s) { return rj_arith_v_fma_f64_w32(f, uint32_t(e), 0, d, a, b, c, s); }}},
      {"gfx11_w64",
       64,
       pre_gfx12,
       {[](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_add_f64_w64(f, e, 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *,
           uint32_t *s) { return rj_arith_v_mul_f64_w64(f, e, 0, d, a, b, s); },
        [](uint64_t f, uint64_t e, uint32_t *const *d, const uint32_t *const *a,
           const uint32_t *const *b, const uint32_t *const *c,
           uint32_t *s) { return rj_arith_v_fma_f64_w64(f, e, 0, d, a, b, c, s); }}},
  };
  constexpr uint64_t snan = 0x7ff4000000000000ULL;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const Entry &entry : entries) {
      for (int lane : {3, entry.lanes - 19, entry.lanes - 1}) {
        for (const Case &test : cases) {
          // Exactness does not depend on the guest rounding mode for these inputs; the
          // range and invalid witnesses are checked under nearest-even only.
          const bool any_rounding = !(test.causes & ~inx);
          for (uint64_t rounding = 0; rounding < (any_rounding ? 4 : 1); ++rounding) {
            SCOPED_TRACE(::testing::Message()
                         << entry.name << " cpu " << cpu << " lane " << lane << " op " << test.op
                         << " case " << (&test - cases) << " rounding " << rounding);
            uint32_t words[8][64];
            for (int l = 0; l < 64; ++l) {
              for (int r = 0; r < 6; r += 2) {
                words[r][l] = uint32_t(snan);
                words[r + 1][l] = uint32_t(snan >> 32);
              }
              words[6][l] = words[7][l] = 0xdeadbeefU;
            }
            const uint64_t operands[] = {test.a, test.b, test.c};
            for (int r = 0; r < 3; ++r) {
              words[2 * r][lane] = uint32_t(operands[r]);
              words[2 * r + 1][lane] = uint32_t(operands[r] >> 32);
            }
            uint32_t *d[] = {words[6], words[7]};
            const uint32_t *a[] = {words[0], words[1]}, *b[] = {words[2], words[3]},
                           *c[] = {words[4], words[5]};
            for (uint64_t semantics : {RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                                       RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
              uint32_t status = 0x80000000U;
              ASSERT_EQ(entry.call[test.op](cpu | semantics | entry.fp | rounding << 24,
                                            uint64_t(1) << lane, d, a, b, c, &status),
                        RJ_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x80000000U | test.causes);
            }
          }
        }
      }
    }
  }
}

// An ordinary inexact lane and an invalid lane share one eight-lane block, and an exact lane
// shares another with an overflowing lane. Settling one lane must not drop its neighbour.
TEST(FpF64Rdna, ScreenedAndClassifiedLanesInOneBlock) {
  constexpr uint64_t one = 0x3ff0000000000000ULL;
  const uint64_t inputs[][2] = {
      {one, 0x3c30000000000000ULL},                   // lane 8: 1 + 2^-60, INEXACT
      {0x7ff0000000000000ULL, 0xfff0000000000000ULL}, // lane 9: inf - inf, INVALID
      {one, one},                                     // lane 16: exact
      {0x7fefffffffffffffULL, 0x7fefffffffffffffULL}, // lane 17: OVERFLOW | INEXACT
  };
  const int lanes[] = {8, 9, 16, 17};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    uint32_t words[6][32]{};
    for (int i = 0; i < 4; ++i) {
      words[0][lanes[i]] = uint32_t(inputs[i][0]);
      words[1][lanes[i]] = uint32_t(inputs[i][0] >> 32);
      words[2][lanes[i]] = uint32_t(inputs[i][1]);
      words[3][lanes[i]] = uint32_t(inputs[i][1] >> 32);
    }
    uint32_t *d[] = {words[4], words[5]};
    const uint32_t *a[] = {words[0], words[1]}, *b[] = {words[2], words[3]};
    for (auto [exec, expected] : {std::pair{0x300U, 0x21U}, std::pair{0x30000U, 0x28U},
                                  std::pair{0x10100U, 0x20U}, std::pair{0x10000U, 0U}}) {
      SCOPED_TRACE(::testing::Message() << "cpu " << cpu << " exec " << std::hex << exec);
      uint32_t status = 0;
      ASSERT_EQ(
          rj_arith_v_add_f64_w32_gfx12(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                                       exec, 0, d, a, b, &status),
          RJ_ARITH_SUCCESS);
      EXPECT_EQ(status, expected);
    }
  }
}
