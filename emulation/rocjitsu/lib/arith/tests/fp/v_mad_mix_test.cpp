// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Mixed MAD's FP32 intermediate, selected-half rounding, masks and aliases.
#include "common/cpu.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>
#include <type_traits>

namespace {
// Compare SIMD against inherited scalar arithmetic using deterministic raw inputs.
// Selected goldens separately pin the intermediate precision and half rounding.
template <int Lanes, int Half, typename Call> void check(Call call) {
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  const auto cpus = rocjitsu::arith::test::supported_cpu_levels();
  std::minstd_rand random;
  uint32_t a[Lanes], b[Lanes], c[Lanes], expected[Lanes], actual[Lanes];
  const uint32_t *ap = a, *bp = b, *cp = c;
  const uint64_t semantics[] = {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT};
  for (int batch = 0; batch < 8; ++batch) {
    for (int lane = 0; lane < Lanes; ++lane) {
      a[lane] = uint32_t(random()) << 1;
      b[lane] = uint32_t(random()) << 1;
      c[lane] = uint32_t(random()) << 1;
    }
    // 1 + 2^-11 is exactly halfway between neighboring half numbers.
    a[0] = 0x3f800000U;
    b[0] = 0x3f800000U;
    c[0] = 0x3a000000U;
    a[1] = 0x7fc12345U;
    b[1] = 0x3f800000U;
    c[1] = 0;
    a[2] = 0;
    b[2] = 0x7f800000U;
    c[2] = 0;
    // Fused cancellation retains a residual lost by an FP32 product round.
    a[3] = 0x47000400;
    b[3] = 0x3f7ff800;
    c[3] = 0xc7000000;
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      for (uint64_t fp :
           {uint64_t(0), RJ_INTERNAL_ARITH_FP16_OVFL, RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
        for (uint32_t mode : {0U,
                              uint32_t(RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_MIX_F16_B |
                                       RJ_INTERNAL_ARITH_MIX_F16_C),
                              uint32_t(RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_ALU_HIGH_A |
                                       RJ_INTERNAL_ARITH_ALU_NEG_C),
                              uint32_t(RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                       RJ_INTERNAL_ARITH_ALU_NEG_A)}) {
          const uint64_t flags = fp | (uint64_t(rounding) << 24);
          for (int lane = 0; lane < Lanes; ++lane) {
            expected[lane] = c[lane];
          }
          uint32_t *out = expected;
          ASSERT_EQ(call(flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(-1), mode,
                         &out, &ap, &bp, &cp, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          if (!fp && !mode) {
            if constexpr (Half < 0) {
              EXPECT_EQ(expected[3], 0xba000000U);
            } else {
              EXPECT_EQ((expected[3] >> (Half * 16)) & 0xffffU, 0x9000U);
            }
            if constexpr (Half < 0) {
              EXPECT_EQ(expected[0], 0x3f801000U);
            } else {
              EXPECT_EQ((expected[0] >> (Half * 16)) & 0xffffU, rounding == 1 ? 0x3c01U : 0x3c00U);
            }
          }
          for (uint64_t cpu : cpus) {
            for (Mask exec_mask : {Mask(-1), Mask(0x8000000180000001ULL)}) {
              SCOPED_TRACE(::testing::Message()
                           << batch << '/' << rounding << '/' << fp << '/' << mode << '/' << cpu);
              for (int lane = 0; lane < Lanes; ++lane) {
                actual[lane] = c[lane];
              }
              out = actual;
              const uint32_t *alias = actual;
              uint32_t status = 0x12345678U;
              ASSERT_EQ(call(flags | cpu | semantics[batch % std::size(semantics)], exec_mask, mode,
                             &out, &ap, &bp, &alias, &status),
                        RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x12345678U);
              for (int lane = 0; lane < Lanes; ++lane) {
                EXPECT_EQ(actual[lane], (exec_mask >> lane) & 1 ? expected[lane] : c[lane]) << lane;
              }
            }
          }
        }
      }
    }
  }
  if constexpr (Half >= 0) {
    // FP32 intermediate rounds to a half tie: direct single-round FMA gives e5a1.
    a[0] = 0x4782;
    b[0] = 0xda00;
    c[0] = 0x03e1;
    uint32_t *out = actual;
    const uint32_t mode =
        RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_MIX_F16_B | RJ_INTERNAL_ARITH_MIX_F16_C;
    ASSERT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(1), mode, &out, &ap, &bp,
                   &cp, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ((actual[0] >> (Half * 16)) & 0xffffU, 0xe5a2U);
  }
}
} // namespace

// FP32 output ignores guest rounding while retaining source selection and modifiers.
TEST(MixedMad, Float) {
  check<32, -1>(rj_internal_arith_v_mad_mix_f32_w32);
  check<64, -1>(rj_internal_arith_v_mad_mix_f32_w64);
}

// Low and high halves share the same guest-rounded arithmetic and alias contracts.
TEST(MixedMad, Half) {
  check<32, 0>(rj_internal_arith_v_mad_mixlo_f16_w32);
  check<64, 0>(rj_internal_arith_v_mad_mixlo_f16_w64);
  check<32, 1>(rj_internal_arith_v_mad_mixhi_f16_w32);
  check<64, 1>(rj_internal_arith_v_mad_mixhi_f16_w64);
}

TEST(MixedMad, Gfx950ExactAndContracts) {
  const auto cpus = rocjitsu::arith::test::supported_cpu_levels();
  auto check_half = [&]<int Lanes, int Half>(auto call) {
    using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
    uint32_t a[Lanes]{}, b[Lanes]{}, c[Lanes]{}, d[Lanes]{};
    const uint32_t *ap = a, *bp = b, *cp = c;
    uint32_t *dp = d;
    // Direct single-round mixed FMA gives 0xe5a1 on MI350X while preserving the unselected half.
    a[0] = 0x4782U;
    b[0] = 0xda00U;
    c[0] = 0x03e1U;
    const uint32_t mode =
        RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_MIX_F16_B | RJ_INTERNAL_ARITH_MIX_F16_C;
    for (uint64_t cpu : cpus) {
      for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                           RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        a[0] = 0x4782U;
        b[0] = 0xda00U;
        c[0] = 0x03e1U;
        d[0] = 0xa5a55a5aU;
        uint32_t status = 0x12345678U;
        ASSERT_EQ(call(cpu | sem | RJ_INTERNAL_ARITH_FP_IEEE_MODE, Mask(1), mode, &dp, &ap, &bp,
                       &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x12345678U);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0xe5a1U);
        EXPECT_EQ((d[0] >> ((1 - Half) * 16)) & 0xffffU,
                  (0xa5a55a5aU >> ((1 - Half) * 16)) & 0xffffU);

        // Split F16/F32 input denormals: flushing F16 inputs drops subnormal C=0x03e1 (-> 0xe5a2),
        // while preserving F16 inputs with F32 input flush keeps C=0x03e1 (-> 0xe5a1).
        ASSERT_EQ(call(cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16, Mask(1), mode,
                       &dp, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x12345678U);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0xe5a2U);
        ASSERT_EQ(call(cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                       Mask(1), mode, &dp, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x12345678U);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0xe5a1U);

        // Asymmetric half output-only vs input-only flushing (0x0400 * 0x3800 + 0 = 0x0200):
        a[0] = 0x0400U;
        b[0] = 0x3800U;
        c[0] = 0U;
        ASSERT_EQ(call(cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                       Mask(1), mode, &dp, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0x0200U);
        ASSERT_EQ(call(cpu | sem | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, Mask(1), mode, &dp,
                       &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0x0000U);

        // Half outputs quiet sNaN payloads even when IEEE=0 (MI350X wave3c).
        a[0] = 0x7c05U;
        b[0] = 0x3c00U;
        c[0] = 0U;
        ASSERT_EQ(call(cpu | sem, Mask(1), mode, &dp, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x12345678U);
        EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0x7e05U);
      }
      // Loose retains the fast FP32-intermediate SIMD path (0xe5a2).
      a[0] = 0x4782U;
      b[0] = 0xda00U;
      c[0] = 0x03e1U;
      d[0] = 0xa5a55a5aU;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                     Mask(1), mode, &dp, &ap, &bp, &cp, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ((d[0] >> (Half * 16)) & 0xffffU, 0xe5a2U);
      // DPP flags, reserved semantics, and invalid F16 input-denorm encoding return INVALID_FLAGS
      // without modifying outputs.
      d[0] = 0xdeadbeefU;
      EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, Mask(1),
                     mode | (1ULL << 32), &dp, &ap, &bp, &cp, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(d[0], 0xdeadbeefU);
      EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(1),
                     mode | (1ULL << 32), &dp, &ap, &bp, &cp, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(d[0], 0xdeadbeefU);
      EXPECT_EQ(call(cpu | (4ULL << 16), Mask(1), mode, &dp, &ap, &bp, &cp, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(d[0], 0xdeadbeefU);
      EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                         RJ_INTERNAL_ARITH_FP_INPUT_DENORMALS_F16_MASK,
                     Mask(1), mode, &dp, &ap, &bp, &cp, nullptr),
                RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
      EXPECT_EQ(d[0], 0xdeadbeefU);
    }
  };
  check_half.template operator()<32, 0>(rj_internal_arith_v_mad_mixlo_f16_w32_gfx942);
  check_half.template operator()<64, 0>(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942);
  check_half.template operator()<32, 1>(rj_internal_arith_v_mad_mixhi_f16_w32_gfx942);
  check_half.template operator()<64, 1>(rj_internal_arith_v_mad_mixhi_f16_w64_gfx942);
  check_half.template operator()<32, 0>(rj_internal_arith_v_mad_mixlo_f16_w32_gfx950);
  check_half.template operator()<64, 0>(rj_internal_arith_v_mad_mixlo_f16_w64_gfx950);
  check_half.template operator()<32, 1>(rj_internal_arith_v_mad_mixhi_f16_w32_gfx950);
  check_half.template operator()<64, 1>(rj_internal_arith_v_mad_mixhi_f16_w64_gfx950);

  // FP32 mixed FMA honors guest rounding, symmetric and asymmetric denormal flushing,
  // bit_exact_strict_with_fp_status zero-TRAPSTS execution, and IEEE=1 sNaN quieting vs IEEE=0
  // sNaN preservation (MI350X wave2_3f and wave3c captures).
  for (uint64_t cpu : cpus) {
    uint32_t a[64]{}, b[64]{}, c[64]{}, d[64]{};
    const uint32_t *ap = a, *bp = b, *cp = c;
    uint32_t *dp = d;
    a[0] = 0x3f800000U;
    b[0] = 0x3f800000U;
    c[0] = 0x33800000U; // 2^-24 tie: RNE -> 1.0, RTP -> nextafter(1.0, +inf)
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_UP,
                  1ULL, 0, &dp, &ap, &bp, &cp, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x3f800001U);

    // MI350X wave2_3f row 2 (symmetric allow_all vs flush_all):
    a[0] = 0x80000000U;
    b[0] = 0xa526e039U;
    c[0] = 0x0052cc02U;
    ASSERT_EQ(
        rj_internal_arith_v_mad_mix_f32_w64_gfx950(
            cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
            1ULL, 0, &dp, &ap, &bp, &cp, nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x0052cc02U);
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                  1ULL, 0, &dp, &ap, &bp, &cp, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x00000000U);

    // Asymmetric output-only (FP_DENORM_32=1) vs input-only (FP_DENORM_32=2) flushing on
    // 0x00800000 * 0.5 + 0 = 0x00400000 across bit_exact_best_effort, bit_exact_strict, and
    // bit_exact_strict_with_fp_status (MI350X wave3c).
    a[0] = 0x00800000U;
    b[0] = 0x3f000000U;
    c[0] = 0U;
    for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      uint32_t status = 0xa5a55a5aU;
      ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx950(
                    cpu | sem | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                    1ULL, 0, &dp, &ap, &bp, &cp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d[0], 0x00000000U);
      EXPECT_EQ(status, 0xa5a55a5aU);

      ASSERT_EQ(
          rj_internal_arith_v_mad_mix_f32_w64_gfx950(cpu | sem | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                                         RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                                                     1ULL, 0, &dp, &ap, &bp, &cp, &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d[0], 0x00400000U);
      EXPECT_EQ(status, 0xa5a55a5aU);
    }

    // MI350X wave2_3f row 32 + wave3c: IEEE=1 quiets sNaN while IEEE=0 preserves sNaN, and mode 3
    // leaves trapsts untouched.
    a[0] = 0x7f800005U;
    b[0] = 0x7f800000U;
    c[0] = 0xbf2a33e3U;
    uint32_t status = 0x77777777U;
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                  1ULL, 0, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7fc00005U);
    EXPECT_EQ(status, 0x77777777U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0x77777777U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w32_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1U, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0x77777777U);

    // MI300X (gfx942) matches MI350X across exact modes 1-3, asymmetric denormals, IEEE=0/1 sNaN,
    // and zero TRAPSTS.
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                  1ULL, 0, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7fc00005U);
    EXPECT_EQ(status, 0x77777777U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0x77777777U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w32_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1U, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0x77777777U);

    a[0] = 0x00800000U;
    b[0] = 0x3f000000U;
    c[0] = 0U;
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                  1ULL, 0, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x00400000U);
    EXPECT_EQ(status, 0x77777777U);

    // MI300X (gfx942) Wave 3C (20-mode asymmetric FP_DENORM), final_micro_closure (18-mode
    // asymmetric FP_ROUND), and Wave 2 3F (FP16_OVFL) witness rows:
    constexpr uint64_t kAllF16 =
        RJ_INTERNAL_ARITH_MIX_F16_A | RJ_INTERNAL_ARITH_MIX_F16_B | RJ_INTERNAL_ARITH_MIX_F16_C;

    // 1) MIX_F32 (FP16 sources): 0x0200 * 0x3c00 + 0 -> 0 -> 0x38000000 across the measured
    //    m300_w3c asym32 IEEE=1 single-bit pair MODE=0x230 -> 0x270 and IEEE=0 MODE=0x000/0x030 ->
    //    0x0c0/0x0f0 presets; the single-bit IEEE=0 MODE=0x070 expectation below is inferred from
    //    those measured pairs.
    a[0] = 0x0200U;
    b[0] = 0x3c00U;
    c[0] = 0U;
    status = 0U;
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x38000000U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0U);
    EXPECT_EQ(status, 0U);

    // Inferred single-bit IEEE=0 MODE=0x070 expectation (FP16 input denorms preserved, IEEE=0).
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x38000000U);
    EXPECT_EQ(status, 0U);

    // 2) MIXLO_F16 (FP16 sources): 0x0400 * 0x3800 + 0 -> 0 -> 0x0200 across the measured
    //    m300_w3c asym32 IEEE=1 single-bit pair MODE=0x230 -> 0x2b0 and IEEE=0 MODE=0x000/0x030 ->
    //    0x0c0/0x0f0 presets; the single-bit IEEE=0 MODE=0x0b0 expectation below is inferred from
    //    those measured pairs.
    a[0] = 0x0400U;
    b[0] = 0x3800U;
    c[0] = 0U;
    d[0] = 0xabcd0000U;
    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xabcd0000U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xabcd0200U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xabcd0000U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xabcd0000U);
    EXPECT_EQ(status, 0U);

    // Inferred single-bit IEEE=0 MODE=0x0b0 expectation (FP16 output denorms preserved while FP16
    // input denorms are flushed, IEEE=0).
    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xabcd0200U);
    EXPECT_EQ(status, 0U);

    // 3) MIX_F32 (FP32 sources, IEEE=0 at MODE=0x0f0): 0 * 0x7f800005 + 0 preserves signaling NaN
    //    in either operand order without raising TRAPSTS.
    a[0] = 0U;
    b[0] = 0x7f800005U;
    c[0] = 0U;
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0U);

    a[0] = 0x7f800005U;
    b[0] = 0U;
    ASSERT_EQ(rj_internal_arith_v_mad_mix_f32_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800005U);
    EXPECT_EQ(status, 0U);

    // 4) MIXLO_F16 directed rounding (MODE=0x2f1 RNE_16_64 -> 0x3c00 vs MODE=0x2f4 RTP_16_64 ->
    //    0x3c01 on 0x0400 * 0x0400 + 0x3c00).
    a[0] = 0x0400U;
    b[0] = 0x0400U;
    c[0] = 0x3c00U;
    d[0] = 0x12340000U;
    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x12343c00U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_UP |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x12343c01U);
    EXPECT_EQ(status, 0U);

    // 5) MIXLO_F16 FP16_OVFL saturation (MODE=0x2f0 -> 0x7c00 vs MODE=0x8002f0 -> 0x7bff on
    //    0x7bff * 0x4000 + 0).
    a[0] = 0x7bffU;
    b[0] = 0x4000U;
    c[0] = 0U;
    d[0] = 0x56780000U;
    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x56787c00U);
    EXPECT_EQ(status, 0U);

    ASSERT_EQ(rj_internal_arith_v_mad_mixlo_f16_w64_gfx942(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP16_OVFL |
                      RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16,
                  1ULL, kAllF16, &dp, &ap, &bp, &cp, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x56787bffU);
    EXPECT_EQ(status, 0U);
  }
}
