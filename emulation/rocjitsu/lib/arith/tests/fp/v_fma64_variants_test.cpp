// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CDNA accumulating and literal FP64 FMA forms share directed-rounding goldens.
#include "common/cpu.h"
#include "common/semantics.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"

#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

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
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
          EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
          continue;
        }
        if (!Exact && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
          EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          continue;
        }
        ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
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
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT;
    ASSERT_EQ(call(flags, Mask(1), RJ_INTERNAL_ARITH_ALU_ABS_C, d, a, a, &state),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(words[1][0], 0x3ff00000U);
    ASSERT_EQ(call(flags, Mask(1), 0, d, a, a, &state), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(words[0][0], 0U);
    EXPECT_EQ(words[1][0], 0x40000000U);
    EXPECT_EQ(words[1][1], 0x3ff00000U);
  }
}
// A product just below the smallest normal under FP64 output flushing. gfx1250 rounds before
// flushing, so rounding can rescue the smallest normal. MI300X and MI350X judge tininess after
// rounding (as gfx11 and gfx12 do) and flush it under every rounding mode: the MI300X corpus
// returns 0 for V_MUL_F64 0x3fefffff_ffffffff * 0x00100000_00000000 at MODE 0x300/0x340 (RNE,
// FP64 output flushing, IEEE set) and 0x100/0x140 (IEEE clear), and 0x00100000_00000000 at
// 0x380/0x3c0 (outputs kept).
template <int Lanes, bool TinyProductFlush = false, typename Call>
void check_min_normal(Call call) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      uint32_t av[2][Lanes]{}, bv[2][Lanes]{}, dv[2][Lanes]{};
      av[1][0] = 0x00100000U;
      bv[0][0] = 0xffffffffU;
      bv[1][0] = 0x3fefffffU;
      const uint32_t *a[] = {av[0], av[1]}, *b[] = {bv[0], bv[1]};
      uint32_t *d[] = {dv[0], dv[1]};
      uint32_t status = 0;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | (uint64_t(rounding) << 24),
                     1, 0, d, a, b, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(dv[0][0], 0U);
      EXPECT_EQ(dv[1][0], !TinyProductFlush && rounding < 2 ? 0x00100000U : 0U);
    }
  }
}
} // namespace

TEST(FpFmacF64W32Gfx942, Arithmetic) {
  check_variant<32, true>(accumulating<32>(rj_internal_arith_v_fmac_f64_w32_gfx942));
  check_accumulator_alias<32>(rj_internal_arith_v_fmac_f64_w32_gfx942);
  check_min_normal<32, true>(rj_internal_arith_v_fmac_f64_w32_gfx942);
}
TEST(FpFmacF64W64Gfx942, Arithmetic) {
  check_variant<64, true>(accumulating<64>(rj_internal_arith_v_fmac_f64_w64_gfx942));
  check_accumulator_alias<64>(rj_internal_arith_v_fmac_f64_w64_gfx942);
  check_min_normal<64, true>(rj_internal_arith_v_fmac_f64_w64_gfx942);
}
TEST(FpFmacF64W32Gfx950, Arithmetic) {
  check_variant<32, true>(accumulating<32>(rj_internal_arith_v_fmac_f64_w32_gfx950));
  check_accumulator_alias<32>(rj_internal_arith_v_fmac_f64_w32_gfx950);
  check_min_normal<32, true>(rj_internal_arith_v_fmac_f64_w32_gfx950);
}
TEST(FpFmacF64W64Gfx950, Arithmetic) {
  check_variant<64, true>(accumulating<64>(rj_internal_arith_v_fmac_f64_w64_gfx950));
  check_accumulator_alias<64>(rj_internal_arith_v_fmac_f64_w64_gfx950);
  check_min_normal<64, true>(rj_internal_arith_v_fmac_f64_w64_gfx950);
}
TEST(FpFmacF64W32Gfx1250, Arithmetic) {
  check_variant<32>(accumulating<32>(rj_internal_arith_v_fmac_f64_w32_gfx1250));
  check_accumulator_alias<32>(rj_internal_arith_v_fmac_f64_w32_gfx1250);
  check_min_normal<32>(rj_internal_arith_v_fmac_f64_w32_gfx1250);
}
TEST(FpFmamkF64W32Gfx1250, Arithmetic) {
  check_variant<32>([](auto flags, auto mask, auto d, auto a, auto b, auto status) {
    return rj_internal_arith_v_fmamk_f64_w32_gfx1250(flags, mask, 0, d, a, 0x3ff0000000000000ULL, b,
                                                     status);
  });
}
TEST(FpFmaakF64W32Gfx1250, Arithmetic) {
  check_variant<32>([](auto flags, auto mask, auto d, auto a, auto, auto status) {
    return rj_internal_arith_v_fmaak_f64_w32_gfx1250(flags, mask, 0, d, a, a, 0x3ca0000000000000ULL,
                                                     status);
  });
}

// The gfx942 product forms flush the tiny product; gfx1250 keeps round-then-flush.
TEST(FpF64Cdna, ProductRoundThenFlush) {
  check_min_normal<32, true>(rj_internal_arith_v_mul_f64_w32_gfx942);
  check_min_normal<32, true>(
      [](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
        const uint32_t zeros[32]{};
        const uint32_t *c[] = {zeros, zeros};
        return rj_internal_arith_v_fma_f64_w32_gfx942(flags, mask, mode, d, a, b, c, status);
      });
  check_min_normal<32>(rj_internal_arith_v_mul_f64_w32_gfx1250);
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[32]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_internal_arith_v_fma_f64_w32_gfx1250(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<64, true>(rj_internal_arith_v_mul_f64_w64_gfx942);
  check_min_normal<64, true>(
      [](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
        const uint32_t zeros[64]{};
        const uint32_t *c[] = {zeros, zeros};
        return rj_internal_arith_v_fma_f64_w64_gfx942(flags, mask, mode, d, a, b, c, status);
      });
  check_min_normal<64>(rj_internal_arith_v_mul_f64_w64_gfx1250);
  check_min_normal<64>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    const uint32_t zeros[64]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_internal_arith_v_fma_f64_w64_gfx1250(flags, mask, mode, d, a, b, c, status);
  });
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto, auto status) {
    const uint32_t zeros[32]{};
    const uint32_t *c[] = {zeros, zeros};
    return rj_internal_arith_v_fmamk_f64_w32_gfx1250(flags, mask, mode, d, a, 0x3fefffffffffffffULL,
                                                     c, status);
  });
  check_min_normal<32>([](auto flags, auto mask, auto mode, auto d, auto a, auto b, auto status) {
    return rj_internal_arith_v_fmaak_f64_w32_gfx1250(flags, mask, mode, d, a, b, 0, status);
  });
}

// gfx942 and gfx950 FP64 entry points accept mode 2 against MI300X and MI350X captures.
TEST(FpF64Cdna, ExactAndLooseOnlyQualification) {
  using Unary32 = decltype(&rj_internal_arith_v_trunc_f64_w32_gfx942);
  using Unary64 = decltype(&rj_internal_arith_v_trunc_f64_w64_gfx942);
  using Binary32 = decltype(&rj_internal_arith_v_add_f64_w32_gfx942);
  using Binary64 = decltype(&rj_internal_arith_v_add_f64_w64_gfx942);
  const Unary32 unary_942_w32[] = {
      rj_internal_arith_v_trunc_f64_w32_gfx942, rj_internal_arith_v_ceil_f64_w32_gfx942,
      rj_internal_arith_v_rndne_f64_w32_gfx942, rj_internal_arith_v_floor_f64_w32_gfx942,
      rj_internal_arith_v_fract_f64_w32_gfx942, rj_internal_arith_v_frexp_mant_f64_w32_gfx942};
  const Unary64 unary_942_w64[] = {
      rj_internal_arith_v_trunc_f64_w64_gfx942, rj_internal_arith_v_ceil_f64_w64_gfx942,
      rj_internal_arith_v_rndne_f64_w64_gfx942, rj_internal_arith_v_floor_f64_w64_gfx942,
      rj_internal_arith_v_fract_f64_w64_gfx942, rj_internal_arith_v_frexp_mant_f64_w64_gfx942};
  const Unary32 unary_950_w32[] = {
      rj_internal_arith_v_trunc_f64_w32_gfx950, rj_internal_arith_v_ceil_f64_w32_gfx950,
      rj_internal_arith_v_rndne_f64_w32_gfx950, rj_internal_arith_v_floor_f64_w32_gfx950,
      rj_internal_arith_v_fract_f64_w32_gfx950, rj_internal_arith_v_frexp_mant_f64_w32_gfx950};
  const Unary64 unary_950_w64[] = {
      rj_internal_arith_v_trunc_f64_w64_gfx950, rj_internal_arith_v_ceil_f64_w64_gfx950,
      rj_internal_arith_v_rndne_f64_w64_gfx950, rj_internal_arith_v_floor_f64_w64_gfx950,
      rj_internal_arith_v_fract_f64_w64_gfx950, rj_internal_arith_v_frexp_mant_f64_w64_gfx950};
  const Binary32 binary_942_w32[] = {rj_internal_arith_v_add_f64_w32_gfx942,
                                     rj_internal_arith_v_mul_f64_w32_gfx942,
                                     rj_internal_arith_v_fmac_f64_w32_gfx942};
  const Binary64 binary_942_w64[] = {rj_internal_arith_v_add_f64_w64_gfx942,
                                     rj_internal_arith_v_mul_f64_w64_gfx942,
                                     rj_internal_arith_v_fmac_f64_w64_gfx942};
  const Binary32 binary_950_w32[] = {rj_internal_arith_v_add_f64_w32_gfx950,
                                     rj_internal_arith_v_mul_f64_w32_gfx950,
                                     rj_internal_arith_v_fmac_f64_w32_gfx950};
  const Binary64 binary_950_w64[] = {rj_internal_arith_v_add_f64_w64_gfx950,
                                     rj_internal_arith_v_mul_f64_w64_gfx950,
                                     rj_internal_arith_v_fmac_f64_w64_gfx950};

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      const int expected_942 =
          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
              ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
              : RJ_INTERNAL_ARITH_SUCCESS;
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
      EXPECT_EQ(rj_internal_arith_v_fma_f64_w32_gfx942(cpu | semantics, 1U, 0, d, a, b, c, &status),
                expected_942);
      EXPECT_EQ(
          rj_internal_arith_v_fma_f64_w64_gfx942(cpu | semantics, 1ULL, 0, d, a, b, c, &status),
          expected_942);
      EXPECT_EQ(rj_internal_arith_v_fma_f64_w32_gfx950(cpu | semantics, 1U, 0, d, a, b, c, &status),
                expected_950);
      EXPECT_EQ(
          rj_internal_arith_v_fma_f64_w64_gfx950(cpu | semantics, 1ULL, 0, d, a, b, c, &status),
          expected_950);
      EXPECT_EQ(status, 0x55U);
    }
  }
}

// MI300X (2026-11-24) captures: invalid-operation results when no source is NaN (+Inf + -Inf,
// 0 * +-Inf, Fract(+-Inf)) produce canonical negative qNaN 0xfff8000000000000 across all CPU paths,
// while incoming NaNs keep their payload and sign and are quieted only when IEEE mode is set. The
// MI300X corpus (2026-12-02) returns 0x7ff00000_00000001 for both V_FMA_F64(1.0, 1.0,
// 0x7ff00000_00000001) and V_FRACT_F64(0x7ff00000_00000001) in every captured MODE with IEEE clear
// (e.g. 0x100, 0x1f0) and 0x7ff80000_00000001 in every MODE with IEEE set (e.g. 0x300, 0x3f0).
// MI350X agrees; the gfx950 entries share this core.
TEST(FpF64Cdna, InvalidOpCanonicalNegativeNan) {
  constexpr uint64_t kNegQnan = 0xfff8000000000000ULL;
  constexpr uint64_t kPosInf = 0x7ff0000000000000ULL;
  constexpr uint64_t kNegInf = 0xfff0000000000000ULL;
  constexpr uint64_t kOne = 0x3ff0000000000000ULL;
  constexpr uint64_t kPosSnan = 0x7ff0000012345678ULL;
  constexpr uint64_t kPosQnan = 0x7ff8000012345678ULL;

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics : rocjitsu::arith::test::hardware_semantics()) {
      for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        SCOPED_TRACE(testing::Message() << "cpu=" << cpu << " ieee=" << ieee);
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
        ASSERT_EQ(rj_internal_arith_v_add_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        ASSERT_EQ(rj_internal_arith_v_add_f64_w64_gfx942(flags, 1ULL, 0, d, a, b, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);

        // gfx942 selects A even when B is signaling and the host would prefer B's payload.
        set(av, kPosQnan);
        for (uint64_t other : {0xfff80000abcdef01ULL, 0xfff00000abcdef01ULL}) {
          set(bv, other);
          ASSERT_EQ(rj_internal_arith_v_add_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(get(), kPosQnan);
        }
        if (ieee) {
          // A finite first operand leaves B's NaN payload to be quieted in IEEE mode.
          set(av, kOne);
          set(bv, kPosSnan);
          ASSERT_EQ(rj_internal_arith_v_add_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(get(), kPosQnan);
        }

        // The product is valid (+Inf); adding -Inf generates the default NaN.
        set(av, kOne);
        set(bv, kPosInf);
        set(cv, kNegInf);
        ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);

        set(av, 0);
        set(bv, kPosInf);
        ASSERT_EQ(rj_internal_arith_v_mul_f64_w32_gfx942(flags, 1U, 0, d, a, b, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(cv, kOne);
        ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(cv, kPosSnan);
        ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);
        set(av, kOne);
        set(bv, kOne);
        ASSERT_EQ(rj_internal_arith_v_fma_f64_w32_gfx942(flags, 1U, 0, d, a, b, c, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), ieee ? kPosQnan : kPosSnan);

        set(av, 0);
        set(bv, kPosInf);
        set(dv, kOne);
        ASSERT_EQ(rj_internal_arith_v_fmac_f64_w64_gfx942(flags, 1ULL, 0, d, a, b, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), kNegQnan);

        for (uint64_t inf : {kPosInf, kNegInf}) {
          set(av, inf);
          ASSERT_EQ(rj_internal_arith_v_fract_f64_w32_gfx942(flags, 1U, 0, d, a, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(get(), kNegQnan);
          ASSERT_EQ(rj_internal_arith_v_fract_f64_w64_gfx942(flags, 1ULL, 0, d, a, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(get(), kNegQnan);
        }
        set(av, kPosSnan);
        ASSERT_EQ(rj_internal_arith_v_fract_f64_w32_gfx942(flags, 1U, 0, d, a, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(get(), ieee ? kPosQnan : kPosSnan);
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
    {
      const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t status = 0x80000001u;
      ASSERT_EQ(rj_internal_arith_v_fma_f64_w64_gfx12(cpu | semantics, 1ULL << 63, 0, d, a, b, c,
                                                      &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(words[7][63], uint32_t(smallest_normal >> 32));
      EXPECT_EQ(words[6][63], 0u);
      EXPECT_EQ(words[6][0], 0xdeadbeefu);
      EXPECT_EQ(status, 0x80000031u);
    }
  }
}
