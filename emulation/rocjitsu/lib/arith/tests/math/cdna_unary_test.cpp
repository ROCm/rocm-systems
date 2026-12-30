// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CDNA unary entry points retain the existing emulator models and reject new
// strict-exactness claims. Compare to their inherited implementations across CPU paths.

#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rj_arith/detail/rj_arith_scalar.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <type_traits>

namespace {
// Check policy forwarding, masks, aliases and statuses without duplicating the model tests.
template <int Lanes, bool InheritsSqrtStatus = false, typename Call>
void check_inherited(Call call, Call reference) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  Registers<2, Lanes> input;
  std::minstd_rand rng;
  for (int lane = 0; lane < Lanes; ++lane) {
    const uint32_t high = uint32_t(rng() >> 15), low = uint32_t(rng() >> 15);
    input.v[0][lane] = (high << 16) | low;
  }
  input.v[0][0] = 0x7f800001U;
  input.v[0][1] = 0x7f800000U;
  input.v[0][2] = 1;
  input.v[0][3] = 0x80000000U;
  const uint64_t modes[] = {0, RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_OMOD_2 |
                                   RJ_INTERNAL_ARITH_ALU_CLAMP};
  const uint64_t fp_modes[] = {
      0, RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_ROUND_UP};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (uint64_t fp : fp_modes) {
        for (uint64_t mode : modes) {
          for (int aliasing_offset : {0, 1}) {
            Registers<2, Lanes> actual = input, expected = input;
            uint32_t state = 0x80000000U, expected_state = state;
            const uint64_t flags = cpu | semantics | fp;
            const Mask exec_mask = Mask(0xaaaaaaaaaaaaaaaaULL) | 1;
            const int result =
                call(flags, exec_mask, mode, actual.v[aliasing_offset], actual.v[0], &state);
            if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
              EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
              actual.expect_preserved(input, 0, 0);
              EXPECT_EQ(state, expected_state);
              EXPECT_EQ(call(flags, Mask(0), mode, nullptr, nullptr, nullptr), result);
              continue;
            }
            // Only SQRT shares its inherited exception policy. CDNA keeps the other SFUs silent.
            uint32_t reference_state = expected_state;
            ASSERT_EQ(result, reference(flags, exec_mask, mode, expected.v[aliasing_offset],
                                        expected.v[0], &reference_state));
            EXPECT_EQ(state, InheritsSqrtStatus ? reference_state : expected_state);
            for (int reg = 0; reg < 2; ++reg) {
              for (int lane = 0; lane < Lanes; ++lane) {
                EXPECT_EQ(actual.v[reg][lane], expected.v[reg][lane])
                    << cpu << ':' << semantics << ':' << reg << ':' << lane;
              }
            }
            actual.expect_preserved(input, aliasing_offset, 1);
          }
        }
      }
    }
  }
}

// Legacy CDNA RCP_IFLAG quiets NaNs and classifies only signed zero, even with CLAMP.
// These power-of-two results avoid inventing a new reference for the reciprocal approximation.
template <int Lanes, bool Gfx1250, typename Call> void check_rcp_iflag(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  const uint32_t inputs[] = {0,           0x80000000U, 1,           0x3f800000U,
                             0x7f800123U, 0xff800123U, 0x40000000U, 0xc0000000U};
  const uint32_t outputs[] = {0x7f800000U, 0xff800000U, 0x7f800000U, 0x3f800000U,
                              0x7fc00123U, 0xffc00123U, 0x3f000000U, 0xbf000000U};
  Registers<2, Lanes> input;
  for (int lane = 0; lane < Lanes; ++lane) {
    input.v[0][lane] = inputs[lane % 8];
  }
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (uint64_t fp :
           {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE,
            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
            RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
        for (uint64_t mode : {0U, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_CLAMP,
                              RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_CLAMP}) {
          // Exercise each cause independently, including the upper half of Wave64.
          for (Mask exec_mask : {Mask(0x1111111111111111ULL), Mask(0x2222222222222222ULL),
                                 Mask(0xccccccccccccccccULL)}) {
            for (int aliasing_offset : {0, 1}) {
              auto actual = input;
              uint32_t state = 0x80000000U;
              const int result = call(cpu | semantics | fp, exec_mask, mode,
                                      actual.v[aliasing_offset], actual.v[0], &state);
              if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                  semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
                EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
                actual.expect_preserved(input, 0, 0);
                EXPECT_EQ(state, 0x80000000U);
                continue;
              }
              ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
              const bool scale = (mode & RJ_INTERNAL_ARITH_ALU_OMOD_2) &&
                                 (Gfx1250 || ((fp & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
                                              !(fp & RJ_INTERNAL_ARITH_FP_IEEE_MODE)));
              for (int lane = 0; lane < Lanes; ++lane) {
                uint32_t expected = input.v[aliasing_offset][lane];
                if ((exec_mask >> lane) & 1) {
                  expected = outputs[lane % 8];
                  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
                    expected ^= 0x80000000U;
                  }
                  if (scale && (expected & 0x7fffffffU) < 0x7f800000U) {
                    expected += 0x800000U;
                  }
                  if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
                    expected = (expected & 0x80000000U) || (expected & 0x7fffffffU) > 0x7f800000U
                                   ? 0
                               : expected > 0x3f800000U ? 0x3f800000U
                                                        : expected;
                  }
                }
                EXPECT_EQ(actual.v[aliasing_offset][lane], expected)
                    << cpu << ':' << semantics << ':' << fp << ':' << mode << ':' << lane;
              }
              EXPECT_EQ(state, 0x80000000U | (0));
              actual.expect_preserved(input, aliasing_offset, 1);
            }
          }
        }
      }
    }
  }
}
} // namespace

TEST(CdnaMath, Rcp) {
  check_inherited<32>(rj_internal_arith_v_rcp_f32_w32_gfx908, rj_internal_arith_v_rcp_f32_w32);
  check_inherited<64>(rj_internal_arith_v_rcp_f32_w64_gfx908, rj_internal_arith_v_rcp_f32_w64);
  check_inherited<32>(rj_internal_arith_v_rcp_f32_w32_gfx1250,
                      rj_internal_arith_v_rcp_f32_w32_gfx12);
}

TEST(CdnaMath, RcpIflag) {
  check_rcp_iflag<32, false>(rj_internal_arith_v_rcp_iflag_f32_w32_gfx908);
  check_rcp_iflag<64, false>(rj_internal_arith_v_rcp_iflag_f32_w64_gfx908);
  check_rcp_iflag<32, true>(rj_internal_arith_v_rcp_iflag_f32_w32_gfx1250);
}

TEST(CdnaMath, Rsq) {
  check_inherited<32>(rj_internal_arith_v_rsq_f32_w32_gfx908, rj_internal_arith_v_rsq_f32_w32);
  check_inherited<64>(rj_internal_arith_v_rsq_f32_w64_gfx908, rj_internal_arith_v_rsq_f32_w64);
  check_inherited<32>(rj_internal_arith_v_rsq_f32_w32_gfx1250,
                      rj_internal_arith_v_rsq_f32_w32_gfx12);
}

TEST(CdnaMath, Sqrt) {
  check_inherited<32, true>(rj_internal_arith_v_sqrt_f32_w32_gfx908,
                            rj_internal_arith_v_sqrt_f32_w32);
  check_inherited<64, true>(rj_internal_arith_v_sqrt_f32_w64_gfx908,
                            rj_internal_arith_v_sqrt_f32_w64);
  check_inherited<32, true>(rj_internal_arith_v_sqrt_f32_w32_gfx1250,
                            rj_internal_arith_v_sqrt_f32_w32_gfx12);
}

TEST(CdnaMath, Exp) {
  check_inherited<32>(rj_internal_arith_v_exp_f32_w32_gfx908, rj_internal_arith_v_exp_f32_w32);
  check_inherited<64>(rj_internal_arith_v_exp_f32_w64_gfx908, rj_internal_arith_v_exp_f32_w64);
  check_inherited<32>(rj_internal_arith_v_exp_f32_w32_gfx1250,
                      rj_internal_arith_v_exp_f32_w32_gfx12);
}

TEST(CdnaMath, Log) {
  check_inherited<32>(rj_internal_arith_v_log_f32_w32_gfx908, rj_internal_arith_v_log_f32_w32);
  check_inherited<64>(rj_internal_arith_v_log_f32_w64_gfx908, rj_internal_arith_v_log_f32_w64);
  check_inherited<32>(rj_internal_arith_v_log_f32_w32_gfx1250,
                      rj_internal_arith_v_log_f32_w32_gfx12);
}

TEST(CdnaMath, Sin) {
  check_inherited<32>(rj_internal_arith_v_sin_f32_w32_gfx908, rj_internal_arith_v_sin_f32_w32);
  check_inherited<64>(rj_internal_arith_v_sin_f32_w64_gfx908, rj_internal_arith_v_sin_f32_w64);
  check_inherited<32>(rj_internal_arith_v_sin_f32_w32_gfx1250,
                      rj_internal_arith_v_sin_f32_w32_gfx12);
}

TEST(CdnaMath, Cos) {
  check_inherited<32>(rj_internal_arith_v_cos_f32_w32_gfx908, rj_internal_arith_v_cos_f32_w32);
  check_inherited<64>(rj_internal_arith_v_cos_f32_w64_gfx908, rj_internal_arith_v_cos_f32_w64);
  check_inherited<32>(rj_internal_arith_v_cos_f32_w32_gfx1250,
                      rj_internal_arith_v_cos_f32_w32_gfx12);
}

// Older CDNA1/CDNA2 legacy spelling preserves the ordinary inherited numeric and API policy.
TEST(CdnaMath, LegacyExp) {
  check_inherited<32>(rj_internal_arith_v_exp_legacy_f32_w32_gfx908,
                      rj_internal_arith_v_exp_f32_w32);
  check_inherited<64>(rj_internal_arith_v_exp_legacy_f32_w64_gfx908,
                      rj_internal_arith_v_exp_f32_w64);
}

// gfx1250 must not inherit RDNA4 SFU causes (#15150 section 8). Each input below makes the
// RDNA4 _gfx12 sibling raise INVALID; only lane 0 is active. Explicit mode 3 must fail before
// writing D or the status word.
TEST(CdnaMath, Gfx1250SfuRefusesMode3) {
  using Vector = decltype(&rj_internal_arith_v_sin_f32_w32_gfx1250);
  using Scalar = decltype(&rj_internal_arith_v_s_sqrt_f32_gfx1250);
  const struct {
    Vector call;
    uint32_t input;
  } vectors[] = {
      {rj_internal_arith_v_sin_f32_w32_gfx1250, 0x7f800000},
      {rj_internal_arith_v_cos_f32_w32_gfx1250, 0x7f800000},
      {rj_internal_arith_v_sin_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_cos_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_rcp_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_rsq_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_exp_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_log_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_rcp_iflag_f32_w32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_sin_f16_w32_gfx1250, 0xdead7c00},
      {rj_internal_arith_v_cos_f16_w32_gfx1250, 0xdead7c00},
      {rj_internal_arith_v_sin_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_cos_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_rcp_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_rsq_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_sqrt_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_exp_f16_w32_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_log_f16_w32_gfx1250, 0xdead7c01},
  };
  const struct {
    Scalar call;
    uint32_t input;
  } scalars[] = {
      {rj_internal_arith_v_s_rcp_f32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_s_rsq_f32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_s_sqrt_f32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_s_exp_f32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_s_log_f32_gfx1250, 0x7f800001},
      {rj_internal_arith_v_s_rcp_f16_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_s_rsq_f16_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_s_sqrt_f16_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_s_exp_f16_gfx1250, 0xdead7c01},
      {rj_internal_arith_v_s_log_f16_gfx1250, 0xdead7c01},
  };
  using Double = decltype(&rj_internal_arith_v_rcp_f64_w32_gfx1250);
  const Double doubles[] = {rj_internal_arith_v_rcp_f64_w32_gfx1250,
                            rj_internal_arith_v_rsq_f64_w32_gfx1250,
                            rj_internal_arith_v_sqrt_f64_w32_gfx1250};
  const uint64_t reporting = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint32_t seed : {0x10u, 0x00u}) {
      for (const auto &c : vectors) {
        uint32_t a[32], d[32], status = seed;
        std::fill_n(a, 32, 0x3f803c00u);
        std::fill_n(d, 32, 0xcafef00du);
        a[0] = c.input;
        const uint32_t *ap = a;
        uint32_t *dp = d;
        EXPECT_EQ(c.call(cpu | reporting, 1, 0, dp, ap, &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(d[0], 0xcafef00du);
        EXPECT_EQ(status, seed);
      }
      for (const auto &c : scalars) {
        uint32_t d = 0xcafef00du, status = seed;
        EXPECT_EQ(c.call(cpu | reporting, 0, &d, c.input, &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(d, 0xcafef00du);
        EXPECT_EQ(status, seed);
      }
      for (auto call : doubles) {
        uint32_t lo[32]{}, hi[32]{}, dlo[32], dhi[32], status = seed;
        std::fill_n(dlo, 32, 0xcafef00du);
        std::fill_n(dhi, 32, 0xcafef00du);
        lo[0] = 1;
        hi[0] = 0x7ff00000;
        const uint32_t *a[] = {lo, hi};
        uint32_t *d[] = {dlo, dhi};
        EXPECT_EQ(call(cpu | reporting, 1, 0, d, a, &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        EXPECT_EQ(dlo[0], 0xcafef00du);
        EXPECT_EQ(dhi[0], 0xcafef00du);
        EXPECT_EQ(status, seed);
      }
    }
  }
}

TEST(CdnaMath, LegacyLog) {
  check_inherited<32>(rj_internal_arith_v_log_legacy_f32_w32_gfx908,
                      rj_internal_arith_v_log_f32_w32);
  check_inherited<64>(rj_internal_arith_v_log_legacy_f32_w64_gfx908,
                      rj_internal_arith_v_log_f32_w64);
}

namespace {
// Check each CDNA integral core's rounded output scaling, aliasing and selected stores.
template <int Bits, int Lanes, typename Call>
void check_integral_sdwa(Call call, uint32_t expected) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int aliasing_offset : {0, 1}) {
      Registers<2, Lanes> input;
      for (int reg = 0; reg < 2; ++reg) {
        for (int lane = 0; lane < Lanes; ++lane) {
          input.v[reg][lane] = Bits == 16 ? 0x3e003e00U : 0x3fc00000U;
        }
      }
      Registers<2, Lanes> data = input;
      const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
      const uint64_t mode =
          RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2 |
          (Bits == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D : 0U);
      const Mask exec_mask = Mask(1) | (Mask(1) << (Lanes - 1));
      uint32_t status = 0x12345678U;
      ASSERT_EQ(call(flags, exec_mask, mode, data.v[aliasing_offset], data.v[0], &status), 0);
      for (int lane = 0; lane < Lanes; ++lane) {
        const uint32_t output = Bits == 16 ? (expected << 16) | 0x3e00U : expected;
        EXPECT_EQ(data.v[aliasing_offset][lane],
                  (exec_mask >> lane) & 1U ? output : input.v[aliasing_offset][lane]);
      }
      data.expect_preserved(input, aliasing_offset, 1);
      EXPECT_EQ(status, 0x12345678U);
      EXPECT_EQ(call(flags, Mask(0), mode, nullptr, nullptr, nullptr), 0);
      EXPECT_EQ(call(flags, Mask(0), mode | RJ_INTERNAL_ARITH_DPP16, nullptr, nullptr, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    }
  }
}
} // namespace

// The same literal input distinguishes the six operations; no computed arithmetic oracle.
TEST(CdnaIntegral, SdwaOutput) {
  using Call32 = decltype(&rj_internal_arith_v_trunc_f16_w32_gfx942);
  using Call64 = decltype(&rj_internal_arith_v_trunc_f16_w64_gfx942);
  struct Case {
    Call32 f16_wave32;
    Call64 f16_wave64;
    Call32 f32_wave32;
    Call64 f32_wave64;
    uint32_t f16_output, f32_output;
  };
  const Case cases[] = {
      {rj_internal_arith_v_trunc_f16_w32_gfx942, rj_internal_arith_v_trunc_f16_w64_gfx942,
       rj_internal_arith_v_trunc_f32_w32_gfx942, rj_internal_arith_v_trunc_f32_w64_gfx942, 0x4000,
       0x40000000U},
      {rj_internal_arith_v_ceil_f16_w32_gfx942, rj_internal_arith_v_ceil_f16_w64_gfx942,
       rj_internal_arith_v_ceil_f32_w32_gfx942, rj_internal_arith_v_ceil_f32_w64_gfx942, 0x4400,
       0x40800000U},
      {rj_internal_arith_v_floor_f16_w32_gfx942, rj_internal_arith_v_floor_f16_w64_gfx942,
       rj_internal_arith_v_floor_f32_w32_gfx942, rj_internal_arith_v_floor_f32_w64_gfx942, 0x4000,
       0x40000000U},
      {rj_internal_arith_v_rndne_f16_w32_gfx942, rj_internal_arith_v_rndne_f16_w64_gfx942,
       rj_internal_arith_v_rndne_f32_w32_gfx942, rj_internal_arith_v_rndne_f32_w64_gfx942, 0x4400,
       0x40800000U},
      {rj_internal_arith_v_frexp_mant_f16_w32_gfx942, rj_internal_arith_v_frexp_mant_f16_w64_gfx942,
       rj_internal_arith_v_frexp_mant_f32_w32_gfx942, rj_internal_arith_v_frexp_mant_f32_w64_gfx942,
       0x3e00, 0x3fc00000U},
      {rj_internal_arith_v_fract_f16_w32_gfx942, rj_internal_arith_v_fract_f16_w64_gfx942,
       rj_internal_arith_v_fract_f32_w32_gfx942, rj_internal_arith_v_fract_f32_w64_gfx942, 0x3c00,
       0x3f800000U},
  };
  for (const Case &sample : cases) {
    check_integral_sdwa<16, 32>(sample.f16_wave32, sample.f16_output);
    check_integral_sdwa<16, 64>(sample.f16_wave64, sample.f16_output);
    check_integral_sdwa<32, 32>(sample.f32_wave32, sample.f32_output);
    check_integral_sdwa<32, 64>(sample.f32_wave64, sample.f32_output);
  }
}

namespace {
// Check the output gate on exact power-of-two results without recreating native math models.
template <int Lanes, bool ExactMode2 = false, typename Call>
void check_sdwa(Call call, uint32_t bits, uint32_t expected) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (int aliasing_offset : {0, 1}) {
        Registers<2, Lanes> input;
        for (int lane = 0; lane < Lanes; ++lane) {
          input.v[0][lane] = bits;
        }
        auto actual = input;
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_ROUND_UP;
        const uint64_t mode = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2;
        const Mask exec_mask = Mask(1) | (Mask(1) << (Lanes - 1));
        uint32_t status = 0x80000000U;
        const int error =
            call(flags, exec_mask, mode, actual.v[aliasing_offset], actual.v[0], &status);
        EXPECT_EQ(status, 0x80000000U);
        if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
            (!ExactMode2 && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT)) {
          EXPECT_EQ(error, ExactMode2 ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                                      : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          actual.expect_preserved(input, 0, 0);
          continue;
        }
        ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(actual.v[aliasing_offset][lane],
                    (exec_mask >> lane) & 1U ? expected : input.v[aliasing_offset][lane]);
        }
        actual.expect_preserved(input, aliasing_offset, 1);
        EXPECT_EQ(call(flags, Mask(0), mode, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(call(flags, Mask(0), mode | RJ_INTERNAL_ARITH_DPP16, nullptr, nullptr, nullptr),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      }
    }
  }
}
} // namespace

// Native nearest output scales despite preserved guest denormals; SIN/IFLAG keep the MODE gate.
TEST(CdnaUnary, SdwaOutput) {
  struct Case {
    decltype(&rj_internal_arith_v_rcp_f32_w32_gfx942) wave32;
    decltype(&rj_internal_arith_v_rcp_f32_w64_gfx942) wave64;
    uint32_t input, expected;
    bool exact_mode2;
  };
  const Case cases[] = {
      {rj_internal_arith_v_rcp_f32_w32_gfx908, rj_internal_arith_v_rcp_f32_w64_gfx908, 0x3f800000U,
       0x40000000U, false},
      {rj_internal_arith_v_rcp_iflag_f32_w32_gfx908, rj_internal_arith_v_rcp_iflag_f32_w64_gfx908,
       0x3f800000U, 0x3f800000U, false},
      {rj_internal_arith_v_rsq_f32_w32_gfx908, rj_internal_arith_v_rsq_f32_w64_gfx908, 0x3f800000U,
       0x40000000U, false},
      {rj_internal_arith_v_sqrt_f32_w32_gfx908, rj_internal_arith_v_sqrt_f32_w64_gfx908,
       0x40800000U, 0x40800000U, false},
      {rj_internal_arith_v_exp_f32_w32_gfx908, rj_internal_arith_v_exp_f32_w64_gfx908, 0,
       0x40000000U, false},
      {rj_internal_arith_v_log_f32_w32_gfx908, rj_internal_arith_v_log_f32_w64_gfx908, 0x40800000U,
       0x40800000U, false},
      {rj_internal_arith_v_sin_f32_w32_gfx908, rj_internal_arith_v_sin_f32_w64_gfx908, 0x80000000U,
       0x80000000U, false},
      {rj_internal_arith_v_cos_f32_w32_gfx908, rj_internal_arith_v_cos_f32_w64_gfx908, 0,
       0x40000000U, false},
      {rj_internal_arith_v_rcp_f32_w32_gfx942, rj_internal_arith_v_rcp_f32_w64_gfx942, 0x3f800000U,
       0x40000000U, true},
      {rj_internal_arith_v_rcp_iflag_f32_w32_gfx942, rj_internal_arith_v_rcp_iflag_f32_w64_gfx942,
       0x3f800000U, 0x3f800000U, true},
      {rj_internal_arith_v_rsq_f32_w32_gfx942, rj_internal_arith_v_rsq_f32_w64_gfx942, 0x3f800000U,
       0x40000000U, true},
      {rj_internal_arith_v_sqrt_f32_w32_gfx942, rj_internal_arith_v_sqrt_f32_w64_gfx942,
       0x40800000U, 0x40800000U, true},
      {rj_internal_arith_v_exp_f32_w32_gfx942, rj_internal_arith_v_exp_f32_w64_gfx942, 0,
       0x40000000U, true},
      {rj_internal_arith_v_log_f32_w32_gfx942, rj_internal_arith_v_log_f32_w64_gfx942, 0x40800000U,
       0x40800000U, true},
      {rj_internal_arith_v_sin_f32_w32_gfx942, rj_internal_arith_v_sin_f32_w64_gfx942, 0x80000000U,
       0x80000000U, true},
      {rj_internal_arith_v_cos_f32_w32_gfx942, rj_internal_arith_v_cos_f32_w64_gfx942, 0,
       0x40000000U, true},
      {rj_internal_arith_v_exp_legacy_f32_w32_gfx908, rj_internal_arith_v_exp_legacy_f32_w64_gfx908,
       0, 0x40000000U, false},
      {rj_internal_arith_v_log_legacy_f32_w32_gfx908, rj_internal_arith_v_log_legacy_f32_w64_gfx908,
       0x40800000U, 0x40800000U, false},
  };
  for (const Case &sample : cases) {
    if (sample.exact_mode2) {
      check_sdwa<32, true>(sample.wave32, sample.input, sample.expected);
      check_sdwa<64, true>(sample.wave64, sample.input, sample.expected);
    } else {
      check_sdwa<32, false>(sample.wave32, sample.input, sample.expected);
      check_sdwa<64, false>(sample.wave64, sample.input, sample.expected);
    }
  }
  EXPECT_EQ(rj_internal_arith_v_rcp_f32_w32_gfx1250(RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 0,
                                                    RJ_INTERNAL_ARITH_ALU_SDWA, nullptr, nullptr,
                                                    nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
}

namespace {
template <int Lanes, bool ActiveOmodCaptured, bool DenormGatesOmod, typename Call>
void check_gfx950(Call call, Call reference) {
  using namespace rocjitsu::arith::test;
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  Registers<2, Lanes> input;
  std::minstd_rand rng;
  for (int lane = 0; lane < Lanes; ++lane) {
    input.v[0][lane] = (uint32_t(rng() >> 15) << 16) | uint32_t(rng() >> 15);
  }
  input.v[0][0] = 0x7f800001U;
  input.v[0][1] = 0xbf800000U;
  input.v[0][2] = 0U;
  input.v[0][3] = 0x80000000U;
  const uint64_t modes[] = {
      0, RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP,
      RJ_INTERNAL_ARITH_ALU_OMOD_HALF, RJ_INTERNAL_ARITH_ALU_OMOD_4};
  const uint64_t fp_modes[] = {0, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                               RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                   RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                   RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (uint64_t fp : fp_modes) {
        for (uint64_t mode : modes) {
          Registers<2, Lanes> actual = input, expected = input;
          uint32_t state = 0x80000000U, expected_state = state;
          const uint64_t flags = cpu | semantics | fp;
          const Mask exec_mask = Mask(0xaaaaaaaaaaaaaaaaULL) | 3;
          const int result = call(flags, exec_mask, mode, actual.v[1], actual.v[0], &state);
          if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
            actual.expect_preserved(input, 0, 0);
            EXPECT_EQ(state, expected_state);
            continue;
          }
          const bool uncaptured_omod =
              !ActiveOmodCaptured &&
              (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) == RJ_INTERNAL_ARITH_ALU_OMOD_4;
          const bool active_omod =
              uncaptured_omod && !(fp & RJ_INTERNAL_ARITH_FP_IEEE_MODE) &&
              (!DenormGatesOmod || (fp & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS));
          if (active_omod && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
            EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
            actual.expect_preserved(input, 0, 0);
            EXPECT_EQ(state, expected_state);
            continue;
          }
          const uint64_t ref_flags =
              active_omod && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
                  ? (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE
                  : flags;
          ASSERT_EQ(result, reference(ref_flags, exec_mask, mode, expected.v[1], expected.v[0],
                                      &expected_state));
          EXPECT_EQ(state, expected_state);
          for (int lane = 0; lane < Lanes; ++lane) {
            EXPECT_EQ(actual.v[1][lane], expected.v[1][lane]);
          }
        }
      }
    }
  }
}
} // namespace

TEST(CdnaMath, Gfx950ExactAndQualification) {
  check_gfx950<32, true, false>(rj_internal_arith_v_rcp_f32_w32_gfx950,
                                rj_internal_arith_v_rcp_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_rcp_f32_w64_gfx950,
                                rj_internal_arith_v_rcp_f32_w64);
  check_gfx950<32, false, false>(rj_internal_arith_v_rsq_f32_w32_gfx950,
                                 rj_internal_arith_v_rsq_f32_w32);
  check_gfx950<64, false, false>(rj_internal_arith_v_rsq_f32_w64_gfx950,
                                 rj_internal_arith_v_rsq_f32_w64);
  check_gfx950<32, false, false>(rj_internal_arith_v_sqrt_f32_w32_gfx950,
                                 rj_internal_arith_v_sqrt_f32_w32);
  check_gfx950<64, false, false>(rj_internal_arith_v_sqrt_f32_w64_gfx950,
                                 rj_internal_arith_v_sqrt_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_exp_f32_w32_gfx950,
                                rj_internal_arith_v_exp_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_exp_f32_w64_gfx950,
                                rj_internal_arith_v_exp_f32_w64);
  check_gfx950<32, false, false>(rj_internal_arith_v_log_f32_w32_gfx950,
                                 rj_internal_arith_v_log_f32_w32);
  check_gfx950<64, false, false>(rj_internal_arith_v_log_f32_w64_gfx950,
                                 rj_internal_arith_v_log_f32_w64);
  check_gfx950<32, false, true>(rj_internal_arith_v_sin_f32_w32_gfx950,
                                rj_internal_arith_v_sin_f32_w32);
  check_gfx950<64, false, true>(rj_internal_arith_v_sin_f32_w64_gfx950,
                                rj_internal_arith_v_sin_f32_w64);
  check_gfx950<32, false, false>(rj_internal_arith_v_cos_f32_w32_gfx950,
                                 rj_internal_arith_v_cos_f32_w32);
  check_gfx950<64, false, false>(rj_internal_arith_v_cos_f32_w64_gfx950,
                                 rj_internal_arith_v_cos_f32_w64);

  // Active SDWA mul:2 (IEEE=0) is captured across all 7 FP32 SFUs and all FP32 denormal modes
  // (preserving sNaNs at IEEE=0 on V_SIN_F32 SDWA and gating V_SIN_F32 OMOD on output flush), and
  // SDWA mul:4 / div:2 remain qualified on V_RCP_F32 and V_RSQ_F32 when FP32 input/output
  // subnormals are preserved (MODE=0x0f0, #17188), rejecting denormal-flushing presets and other
  // SFUs without writing destination lanes.
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t m2 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    const uint64_t sdwa_omod2 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2;
    const uint64_t sdwa_omod4 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_4;
    const uint64_t sdwa_div2 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF;
    rocjitsu::arith::test::Registers<2, 64> r;
    for (uint64_t flush : {uint64_t{0}, uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS},
                           uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS},
                           uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                    RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}}) {
      r.v[0][0] = 0x40800000U;
      ASSERT_EQ(rj_internal_arith_v_rcp_f32_w64_gfx950(m2 | flush, 1ULL, sdwa_omod2, r.v[1], r.v[0],
                                                       nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[1][0], 0x3f000000U);
      ASSERT_EQ(rj_internal_arith_v_rsq_f32_w64_gfx950(m2 | flush, 1ULL, sdwa_omod2, r.v[1], r.v[0],
                                                       nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[1][0], 0x3f800000U);
      r.v[0][0] = 0x00000000U;
      ASSERT_EQ(rj_internal_arith_v_exp_f32_w64_gfx950(m2 | flush, 1ULL, sdwa_omod2, r.v[1], r.v[0],
                                                       nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[1][0], 0x40000000U);
    }
    // Regression for #17188: preserved-subnormal MODE=0x0f0 accepts SDWA mul:4 and div:2 on
    // V_RCP_F32 and V_RSQ_F32, while denormal-flushing modes (including 0x000) and other SFUs
    // reject them without modifying destination lanes.
    r.v[0][0] = 0x40800000U;
    ASSERT_EQ(rj_internal_arith_v_rcp_f32_w64_gfx950(m2, 1ULL, sdwa_omod4, r.v[1], r.v[0], nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x3f800000U);
    ASSERT_EQ(rj_internal_arith_v_rcp_f32_w64_gfx950(m2, 1ULL, sdwa_div2, r.v[1], r.v[0], nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x3e000000U);
    ASSERT_EQ(rj_internal_arith_v_rsq_f32_w64_gfx950(m2, 1ULL, sdwa_omod4, r.v[1], r.v[0], nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x40000000U);
    ASSERT_EQ(rj_internal_arith_v_rsq_f32_w64_gfx950(m2, 1ULL, sdwa_div2, r.v[1], r.v[0], nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x3e800000U);
    for (uint64_t flush : {uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS},
                           uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS},
                           uint64_t{RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                    RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}}) {
      for (auto fn :
           {rj_internal_arith_v_rcp_f32_w64_gfx950, rj_internal_arith_v_rsq_f32_w64_gfx950}) {
        for (uint64_t mod : {sdwa_omod4, sdwa_div2}) {
          r.v[1][0] = 0xdeadbeefU;
          EXPECT_EQ(fn(m2 | flush, 1ULL, mod, r.v[1], r.v[0], nullptr),
                    RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          EXPECT_EQ(r.v[1][0], 0xdeadbeefU);
        }
      }
    }
    for (uint64_t mod : {sdwa_omod4, sdwa_div2}) {
      r.v[1][0] = 0xdeadbeefU;
      EXPECT_EQ(rj_internal_arith_v_exp_f32_w64_gfx950(m2, 1ULL, mod, r.v[1], r.v[0], nullptr),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(r.v[1][0], 0xdeadbeefU);
    }
    // MI350X V_SIN_F32 SDWA mul:2 preserves sNaN at IEEE=0 even when OMOD is active (FLUSH_OUT=1).
    r.v[0][0] = 0x7f800001U;
    ASSERT_EQ(
        rj_internal_arith_v_sin_f32_w64_gfx950(m2 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                               1ULL, sdwa_omod2, r.v[1], r.v[0], nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x7f800001U);
  }

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool ieee : {false, true}) {
      rocjitsu::arith::test::Registers<2, 64> r;
      r.v[0][0] = 0x7f800123U;
      r.v[0][1] = 0U;
      uint32_t state = 0x10U;
      const uint64_t flags = cpu | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
      ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w64_gfx950(
                    flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 3ULL, 0, r.v[1],
                    r.v[0], &state),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[1][0], ieee ? 0x7fc00123U : 0x7f800123U);
      EXPECT_EQ(r.v[1][1], 0x7f800000U);
      EXPECT_EQ(state, 0x10U);

      uint32_t mode2_state = 0x10U;
      ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                    flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 3U, 0, r.v[1], r.v[0],
                    &mode2_state),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(mode2_state, 0x10U);
      // VOP3 mul:2 and div:2 are captured on V_RCP_IFLAG_F32 (gated only on IEEE=0, even when
      // output denormals are preserved); uncaptured VOP3 mul:4 and active SDWA OMOD reject mode 2.
      r.v[0][2] = 0x40000000U;
      for (uint64_t ftz : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
        ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                      flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ftz, 4U,
                      RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[1], r.v[0], &mode2_state),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[1][2], ieee ? 0x3f000000U : 0x3f800000U);
        ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                      flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ftz, 4U,
                      RJ_INTERNAL_ARITH_ALU_OMOD_HALF, r.v[1], r.v[0], &mode2_state),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[1][2], ieee ? 0x3f000000U : 0x3e800000U);
        if (!ieee) {
          EXPECT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                        flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ftz, 4U,
                        RJ_INTERNAL_ARITH_ALU_OMOD_4, r.v[1], r.v[0], &mode2_state),
                    RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          if (ftz) {
            EXPECT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                          flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | ftz, 4U,
                          RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v[1], r.v[0],
                          &mode2_state),
                      RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          }
        }
      }
      EXPECT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx950(
                    flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 3U, 0,
                    r.v[1], r.v[0], &mode2_state),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
  }
}

TEST(CdnaMath, Gfx942ExactAndQualification) {
  check_gfx950<32, true, false>(rj_internal_arith_v_rcp_f32_w32_gfx942,
                                rj_internal_arith_v_rcp_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_rcp_f32_w64_gfx942,
                                rj_internal_arith_v_rcp_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_rsq_f32_w32_gfx942,
                                rj_internal_arith_v_rsq_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_rsq_f32_w64_gfx942,
                                rj_internal_arith_v_rsq_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_sqrt_f32_w32_gfx942,
                                rj_internal_arith_v_sqrt_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_sqrt_f32_w64_gfx942,
                                rj_internal_arith_v_sqrt_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_exp_f32_w32_gfx942,
                                rj_internal_arith_v_exp_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_exp_f32_w64_gfx942,
                                rj_internal_arith_v_exp_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_log_f32_w32_gfx942,
                                rj_internal_arith_v_log_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_log_f32_w64_gfx942,
                                rj_internal_arith_v_log_f32_w64);
  check_gfx950<32, true, true>(rj_internal_arith_v_sin_f32_w32_gfx942,
                               rj_internal_arith_v_sin_f32_w32);
  check_gfx950<64, true, true>(rj_internal_arith_v_sin_f32_w64_gfx942,
                               rj_internal_arith_v_sin_f32_w64);
  check_gfx950<32, true, false>(rj_internal_arith_v_cos_f32_w32_gfx942,
                                rj_internal_arith_v_cos_f32_w32);
  check_gfx950<64, true, false>(rj_internal_arith_v_cos_f32_w64_gfx942,
                                rj_internal_arith_v_cos_f32_w64);

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t m2 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    const uint64_t sdwa_omod2 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2;
    const uint64_t sdwa_omod4 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_4;
    const uint64_t sdwa_div2 = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF;
    rocjitsu::arith::test::Registers<2, 64> r;
    // Active SDWA mul:4 and div:2 remain uncaptured on gfx942 across all FP32 SFUs.
    r.v[0][0] = 0x40800000U;
    for (uint64_t mod : {sdwa_omod4, sdwa_div2}) {
      r.v[1][0] = 0xdeadbeefU;
      EXPECT_EQ(rj_internal_arith_v_rcp_f32_w64_gfx942(m2, 1ULL, mod, r.v[1], r.v[0], nullptr),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(r.v[1][0], 0xdeadbeefU);
    }
    // MI300X V_SIN_F32 SDWA mul:2 preserves sNaN at IEEE=0 even when OMOD is active (FLUSH_OUT=1).
    r.v[0][0] = 0x7f800001U;
    ASSERT_EQ(
        rj_internal_arith_v_sin_f32_w64_gfx942(m2 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                               1ULL, sdwa_omod2, r.v[1], r.v[0], nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(r.v[1][0], 0x7f800001U);

    // MI300X V_RCP_IFLAG_F32 preserves sNaN at IEEE=0 and qualifies VOP3 mul:2, mul:4, and div:2
    // (gated only on IEEE=0), while active SDWA OMOD rejects mode 2 and mode 3 returns
    // UNSUPPORTED_FP_STATUS.
    for (bool ieee : {false, true}) {
      r.v[0][0] = 0x7f800123U;
      r.v[0][1] = 0x40000000U;
      uint32_t state = 0x10U;
      const uint64_t flags = cpu | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0);
      for (uint64_t omod :
           {uint64_t{0}, uint64_t{RJ_INTERNAL_ARITH_ALU_OMOD_2},
            uint64_t{RJ_INTERNAL_ARITH_ALU_OMOD_4}, uint64_t{RJ_INTERNAL_ARITH_ALU_OMOD_HALF}}) {
        ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(
                      flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 3U, omod, r.v[1],
                      r.v[0], &state),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[1][0], ieee ? 0x7fc00123U : 0x7f800123U);
        const uint32_t want = ieee || omod == 0                      ? 0x3f000000U
                              : omod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? 0x3f800000U
                              : omod == RJ_INTERNAL_ARITH_ALU_OMOD_4 ? 0x40000000U
                                                                     : 0x3e800000U;
        EXPECT_EQ(r.v[1][1], want);
        EXPECT_EQ(state, 0x10U);
      }
      if (!ieee) {
        r.v[1][1] = 0xdeadbeefU;
        EXPECT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(
                      flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                      2U, sdwa_omod2, r.v[1], r.v[0], &state),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(r.v[1][1], 0xdeadbeefU);
      }
      EXPECT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32_gfx942(
                    flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 3U, 0,
                    r.v[1], r.v[0], &state),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    }
  }
}

// Distinguish Loose ROUND/intermediate freedom from the inherited staged model.
TEST(HalfUnaryLoose, RoundingAndIntermediateOverflow) {
  using Call = decltype(&rj_internal_arith_v_ceil_f16_w32_gfx12);
  struct Case {
    Call call;
    uint32_t input;
    uint64_t flags, mode;
    uint16_t loose, staged;
  };
  const Case cases[] = {
      {rj_internal_arith_v_ceil_f16_w32_gfx12, 0x7bff, RJ_INTERNAL_ARITH_FP_ROUND_DOWN,
       RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x7c00, 0x7c00},
      {rj_internal_arith_v_fract_f16_w32_gfx942, 0x9200, RJ_INTERNAL_ARITH_FP_ROUND_UP, 0, 0x3bfe,
       0x3bfe},
      {rj_internal_arith_v_exp_f16_w32_gfx12, 0x4c00, 0, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x7800,
       0x7c00},
      {rj_internal_arith_v_exp_f16_w32_gfx12, 0x4c40, RJ_INTERNAL_ARITH_FP16_OVFL,
       RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x7bff, 0x77ff},
  };
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &test : cases) {
      {
        rocjitsu::arith::test::Registers<2, 32> r;
        r.v[0][0] = test.input;
        uint32_t status = 0x100;
        ASSERT_EQ(test.call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | test.flags, 1U, test.mode,
                            r.v[1], r.v[0], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint16_t value = uint16_t(r.v[1][0]);
        EXPECT_TRUE(value == test.loose || value == test.staged) << cpu << '/' << test.input;
        EXPECT_EQ(r.v[1][0] & 0xffff0000U, 0xdead0000U);
        EXPECT_EQ(r.v[1][1], 0xdeadbeefU);
        EXPECT_EQ(status, 0x100U);
      }
    }
  }
}

namespace {
template <int Lanes, bool Gfx950, typename Call> void check_cdna_retired_legacy_sfu(Call call) {
  using namespace rocjitsu::arith::test;
  using Mask = WaveMask<Lanes>;
  const uint32_t vectors[] = {0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U, 0x3f800000U,
                              0xbf800000U, 0x7f7fffffU, 0xff7fffffU, 0x7f800000U, 0xff800000U,
                              0x7f800001U, 0xff800001U, 0x7fc00005U, 0xffc00005U};
  for (uint64_t cpu : supported_cpu_levels()) {
    // Explicit mode-3 witness with output flushing, IEEE, DX10_CLAMP and CLAMP all off, plus
    // RJ_INTERNAL_ARITH_ALU_OMOD_2: OMOD stays active without output flushing (unlike SIN/COS),
    // turning -1 into +0 and suppressing INVALID on sNaN.
    {
      Registers<2, Lanes> omod_r;
      omod_r.v[0][0] = 0xbf800000U;
      omod_r.v[0][1] = 0x7f800001U;
      omod_r.v[1][0] = 0xdeadbeefU;
      omod_r.v[1][1] = 0xdeadbeefU;
      uint32_t status = 0x20U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                     Mask(3), RJ_INTERNAL_ARITH_ALU_OMOD_2, omod_r.v[1], omod_r.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(omod_r.v[1][0], 0x00000000U);
      EXPECT_EQ(omod_r.v[1][1], 0x7f800001U);
      EXPECT_EQ(status, 0x20U);
    }
    if constexpr (Lanes == 64) {
      // Wave64 identity DPP16 (0xe4) in mode 2 with row mask 0x8 (upper half row 3 only) and
      // lanes 0 and 48 active: only lane 48 must receive -0.0f.
      Registers<2, Lanes> w64_dpp;
      for (int lane = 0; lane < Lanes; ++lane) {
        w64_dpp.v[0][lane] = 0x3f800000U;
        w64_dpp.v[1][lane] = 0xdeadbeefU;
      }
      w64_dpp.v[0][0] = 0xbf800000U;
      w64_dpp.v[0][48] = 0xbf800000U;
      const uint64_t row3_only =
          RJ_INTERNAL_ARITH_DPP16 | (uint64_t(0xe4) << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
          (uint64_t(0x8) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT) | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
      uint32_t status = 0x10U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, Mask(1) | (Mask(1) << 48),
                     row3_only, w64_dpp.v[1], w64_dpp.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(w64_dpp.v[1][0], 0xdeadbeefU);
      EXPECT_EQ(w64_dpp.v[1][48], 0x80000000U);
      EXPECT_EQ(status, 0x10U);
    }
    if constexpr (Gfx950) {
      // Uncaptured gfx950 DPP16 row_newbcast (0x150..0x15f) returns UNSUPPORTED_SEMANTICS in mode 2
      // before modifying outputs.
      for (uint32_t ctrl = 0x150U; ctrl <= 0x15fU; ++ctrl) {
        Registers<2, Lanes> rs;
        rs.v[0][0] = 0xbf800000U;
        rs.v[1][0] = 0xdeadbeefU;
        rs.v[1][1] = 0xdeadbeefU;
        const uint64_t rs_mode = RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_BOUND_CTRL |
                                 (uint64_t(ctrl) << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                                 RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
        uint32_t status = 0x10U;
        EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, Mask(2), rs_mode,
                       rs.v[1], rs.v[0], &status),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(rs.v[1][0], 0xdeadbeefU);
        EXPECT_EQ(rs.v[1][1], 0xdeadbeefU);
        EXPECT_EQ(status, 0x10U);
      }
    }
    {
      // Mode 3 with the only sNaN outside EXEC must leave TRAPSTS and inactive outputs untouched.
      Registers<2, Lanes> inactive_snan;
      for (int lane = 0; lane < Lanes; ++lane) {
        inactive_snan.v[0][lane] = 0x3f800000U;
        inactive_snan.v[1][lane] = 0xdeadbeefU;
      }
      inactive_snan.v[0][1] = 0x7f800001U;
      uint32_t status = 0x20U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                     Mask(1), 0, inactive_snan.v[1], inactive_snan.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(inactive_snan.v[1][0], 0x00000000U);
      EXPECT_EQ(inactive_snan.v[1][1], 0xdeadbeefU);
      EXPECT_EQ(status, 0x20U);
    }
    for (uint64_t semantics : semantics_modes()) {
      const bool report = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      for (bool ieee : {false, true}) {
        for (bool dx10_off : {false, true}) {
          for (bool flush_out : {false, true}) {
            for (uint64_t mode :
                 {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_ABS_A),
                  uint64_t(RJ_INTERNAL_ARITH_ALU_NEG_A),
                  uint64_t(RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A),
                  uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
                  uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
              for (int alias : {0, 1}) {
                Registers<2, Lanes> r;
                for (int lane = 0; lane < Lanes; ++lane) {
                  r.v[0][lane] = vectors[lane % std::size(vectors)];
                  r.v[1][lane] = 0xdeadbeefU;
                }
                const Mask exec = ~Mask(0) ^ Mask(2); // Lane 1 inactive (holds -0.0 or distractor).
                r.v[0][1] = 0x7f800001U;              // Inactive sNaN must not raise INVALID.
                const uint64_t flags =
                    cpu | semantics | (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                    (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
                    (flush_out ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
                uint32_t status = 0x20U;
                uint32_t *dst = r.v[alias];
                ASSERT_EQ(call(flags, exec, mode, dst, r.v[0], &status), RJ_INTERNAL_ARITH_SUCCESS);

                const bool clamp = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
                const bool omod_active = !ieee && ((mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) != 0);
                uint32_t want_exc = 0U;
                for (int lane = 0; lane < Lanes; ++lane) {
                  if (!((exec >> lane) & 1U)) {
                    EXPECT_EQ(dst[lane], alias == 0 ? 0x7f800001U : 0xdeadbeefU);
                    continue;
                  }
                  uint32_t x = vectors[lane % std::size(vectors)];
                  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
                    x &= 0x7fffffffU;
                  }
                  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
                    x ^= 0x80000000U;
                  }
                  const uint32_t mag = x & 0x7fffffffU;
                  const bool is_nan = mag > 0x7f800000U;
                  const bool is_snan = is_nan && !(x & 0x00400000U);
                  if (report && dx10_off && !clamp && !omod_active && is_snan) {
                    want_exc |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
                  }
                  const uint32_t want = is_nan ? ((clamp && !dx10_off) ? 0U
                                                  : ieee               ? (x | 0x00400000U)
                                                                       : x)
                                               : ((clamp || omod_active) ? 0U : (x & 0x80000000U));
                  EXPECT_EQ(dst[lane], want) << "lane=" << lane << " mode=" << mode;
                }
                EXPECT_EQ(status, 0x20U | want_exc);
              }
            }
          }
        }
      }
      // DPP16 quad_perm swap (0xb1) succeeds in modes 0..2 and returns UNSUPPORTED_FP_STATUS in 3.
      Registers<2, Lanes> dpp_r;
      for (int lane = 0; lane < Lanes; ++lane) {
        dpp_r.v[0][lane] = (lane & 1) ? 0xbf800000U : 0x3f800000U;
        dpp_r.v[1][lane] = 0xdeadbeefU;
      }
      const uint64_t dpp_mode = RJ_INTERNAL_ARITH_DPP16 |
                                (uint64_t(0xb1) << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                                RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
      uint32_t status = 0x10U;
      const int err = call(cpu | semantics, ~Mask(0), dpp_mode, dpp_r.v[1], dpp_r.v[0], &status);
      EXPECT_EQ(status, 0x10U);
      if (report) {
        EXPECT_EQ(err, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        EXPECT_EQ(dpp_r.v[1][0], 0xdeadbeefU);
      } else {
        ASSERT_EQ(err, RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(dpp_r.v[1][0], 0x80000000U);
        EXPECT_EQ(dpp_r.v[1][1], 0x00000000U);
      }
    }
  }
}
} // namespace

TEST(CdnaMath, CalibratedLegacyExpAndLogGfx942AndGfx950) {
  check_cdna_retired_legacy_sfu<32, false>(rj_internal_arith_v_exp_legacy_f32_w32_gfx942);
  check_cdna_retired_legacy_sfu<64, false>(rj_internal_arith_v_exp_legacy_f32_w64_gfx942);
  check_cdna_retired_legacy_sfu<32, false>(rj_internal_arith_v_log_legacy_f32_w32_gfx942);
  check_cdna_retired_legacy_sfu<64, false>(rj_internal_arith_v_log_legacy_f32_w64_gfx942);
  check_cdna_retired_legacy_sfu<32, true>(rj_internal_arith_v_exp_legacy_f32_w32_gfx950);
  check_cdna_retired_legacy_sfu<64, true>(rj_internal_arith_v_exp_legacy_f32_w64_gfx950);
  check_cdna_retired_legacy_sfu<32, true>(rj_internal_arith_v_log_legacy_f32_w32_gfx950);
  check_cdna_retired_legacy_sfu<64, true>(rj_internal_arith_v_log_legacy_f32_w64_gfx950);
}
