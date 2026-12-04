// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Preserve the imported gfx10 rounding model and exercise wave-level dispatch/aliasing.
#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/integer.h"
#include "common/semantics.h"
#include "rj_arith/rj_arith.h"
#define RJ_ARITH_IMPL_NAMESPACE interp_test
#include "graphics/rounding.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <gtest/gtest.h>
#include <random>

namespace {
using namespace rocjitsu::arith;
// Wave64 uses both halves of EXEC and retains the shared half-source selector.
TEST(Gfx10Interpolation, Wave64) {
  using Call = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                       const uint32_t *const *, const uint32_t *const *);
  const Call calls[] = {rj_arith_v_interp_mov_f32_w64_gfx10,  rj_arith_v_interp_p1_f32_w64_gfx10,
                        rj_arith_v_interp_p2_f32_w64_gfx10,   rj_arith_v_interp_p1ll_f16_w64_gfx10,
                        rj_arith_v_interp_p1lv_f16_w64_gfx10, rj_arith_v_interp_p2_f16_w64_gfx10,
                        rj_arith_v_interp_p1_f32_w64_gfx1030, rj_arith_v_interp_p2_f32_w64_gfx1030};
  for (int op = 0; op < 8; ++op) {
    const bool is_half = op >= 3 && op <= 5;
    const bool is_p1_half = op == 3 || op == 4;
    const bool is_p2_half = op == 5;
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (bool negative : {false, true}) {
        uint32_t a[64], b[64], c[64];
        const uint32_t original = is_half ? 0x3c004000 : 0x3f800000;
        std::fill_n(a, 64, original);
        std::fill_n(b, 64, 0x40000000);
        std::fill_n(c, 64, is_p1_half ? 0x3c004200 : 0x40400000);
        uint32_t *d = a;
        const uint32_t *ap = a, *bp = b, *cp = c;
        const uint64_t exec_mask = (1ULL << 63) | 2;
        const uint64_t mode = (is_half ? RJ_ARITH_ALU_HIGH_A : 0) |
                              (is_p2_half ? RJ_ARITH_ALU_HIGH_D : 0) |
                              (negative ? RJ_ARITH_ALU_NEG_B : 0);
        ASSERT_EQ(
            calls[op](cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY, exec_mask, mode, &d, &ap, &bp, &cp),
            RJ_ARITH_SUCCESS);
        uint32_t expected = op == 0      ? 0x3f800000
                            : is_p1_half ? (negative ? 0xbf800000 : 0x40400000)
                                         : (negative ? 0x3f800000 : 0x40a00000);
        if (is_p2_half) {
          expected = (negative ? 0x3c000000 : 0x45000000) | 0x4000;
        }
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(a[lane], ((exec_mask >> lane) & 1) ? expected : original);
        }
      }
    }
  }
}

// Verified on AMD Radeon RX 6800 XT (gfx1030) and RX 5700 XT (gfx1010):
// V_INTERP_P2_F16 uses A > B > C NaN priority, quieting the selected FP16 sNaN
// payload (0x7dc2 -> 0x7fc2) consistently across all CPU tiers.
TEST(Gfx10Interpolation, HalfNonfinitePolicy) {
  uint32_t a[32], b[32], c[32], actual[32]{};
  std::fill_n(a, 32, 0x7dc2);
  std::fill_n(b, 32, 0x7fd8edf8);
  std::fill_n(c, 32, 0xb8efc9dc);
  const uint32_t *ap = a, *bp = b, *cp = c;
  uint32_t *dp = actual;
  const uint64_t mode = RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_ABS_C;
  for (uint64_t semantics : test::hardware_semantics()) {
    const uint64_t flags = semantics | RJ_ARITH_FP_ROUND_DOWN;
    for (uint64_t cpu : test::supported_cpu_levels()) {
      std::fill_n(actual, 32, 0xa5a50000u);
      ASSERT_EQ(rj_arith_v_interp_p2_f16_w32_gfx10(flags | cpu, ~0U, mode, &dp, &ap, &bp, &cp),
                RJ_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(actual[lane], 0xa5a57fc2u);
      }
    }
  }
}

TEST(Gfx10InterpolationModel, RoundingAndSignedZero) {
  for (uint32_t mode = 0; mode < 4; ++mode) {
    const uint32_t expected = mode == 1 ? 0x3f800001u : 0x3f800000u;
    EXPECT_EQ(
        std::bit_cast<uint32_t>(graphics_rounding::fma_f32(1.0f, 1.0f, 0x1p-24f, mode, 3, false)),
        expected);
    EXPECT_EQ(
        std::bit_cast<uint32_t>(graphics_rounding::fma_f32(1.0f, 1.0f, -1.0f, mode, 3, false)),
        mode == 2 ? 0x80000000u : 0u);
    EXPECT_EQ(
        std::bit_cast<uint32_t>(graphics_rounding::fma_f32(-0.0f, 1.0f, -0.0f, mode, 3, false)),
        0x80000000u);
  }
}

TEST(Gfx10InterpolationModel, MixedF16FmaExactZeroSigns) {
  struct Case {
    uint32_t a, b, c;
    std::array<uint16_t, 4> expected;
  };
  constexpr std::array<Case, 8> cases{{
      {0, 0x3f800000, 0, {0, 0, 0, 0}},
      {0, 0x3f800000, 0x80000000, {0, 0, 0x8000, 0}},
      {0x80000000, 0x3f800000, 0, {0, 0, 0x8000, 0}},
      {0x80000000, 0x3f800000, 0x80000000, {0x8000, 0x8000, 0x8000, 0x8000}},
      {0, 0xbf800000, 0, {0, 0, 0x8000, 0}},
      {0, 0xbf800000, 0x80000000, {0x8000, 0x8000, 0x8000, 0x8000}},
      {0x80000000, 0xbf800000, 0, {0, 0, 0, 0}},
      {0x80000000, 0xbf800000, 0x80000000, {0, 0, 0x8000, 0}},
  }};
  for (const auto &test : cases) {
    for (bool zero_second : {false, true}) {
      for (bool swap : {false, true}) {
        for (bool clamp : {false, true}) {
          for (uint32_t mode = 0; mode < 4; ++mode) {
            uint32_t a = test.a, b = zero_second ? test.b & 0x80000000u : test.b;
            if (swap) {
              std::swap(a, b);
            }
            const uint16_t actual = graphics_rounding::fma_f32_to_f16_nearest_environment(
                std::bit_cast<float>(a), std::bit_cast<float>(b), std::bit_cast<float>(test.c),
                mode, clamp, false, false);
            EXPECT_EQ(actual, clamp ? 0u : test.expected[mode]);
          }
        }
      }
    }
  }
}

TEST(Gfx10InterpolationModel, MixedF16FmaCancellationAcrossF32Range) {
  constexpr std::array<std::array<uint32_t, 3>, 5> cases{{
      {0x7f7fffff, 0x3f800000, 0xff7fffff},
      {1, 0x3f800000, 0x80000001},
      {0x00800000, 0x3f000000, 0x80400000},
      {0x5f800000, 0x1f800000, 0xbf800000},
      {0x00800000, 0x34000000, 0x80000001},
  }};
  for (const auto &test : cases) {
    for (uint32_t mode = 0; mode < 4; ++mode) {
      EXPECT_EQ(graphics_rounding::fma_f32_to_f16_nearest_environment(
                    std::bit_cast<float>(test[0]), std::bit_cast<float>(test[1]),
                    std::bit_cast<float>(test[2]), mode, false, false, false),
                mode == 2 ? 0x8000u : 0u);
    }
  }
  // These products are far below F16 range, but are nonzero F64 values. A
  // sign-only repair must not turn directed underflow into exact cancellation.
  for (uint32_t mode = 0; mode < 4; ++mode) {
    EXPECT_EQ(graphics_rounding::fma_f32_to_f16_nearest_environment(std::bit_cast<float>(1u),
                                                                    std::bit_cast<float>(1u), 0.0f,
                                                                    mode, false, false, false),
              mode == 1 ? 1u : 0u);
    EXPECT_EQ(graphics_rounding::fma_f32_to_f16_nearest_environment(
                  std::bit_cast<float>(0x80000001u), std::bit_cast<float>(1u), 0.0f, mode, false,
                  false, false),
              mode == 2 ? 0x8001u : 0x8000u);
  }
}

TEST(Gfx10InterpolationModel, FusedResultAndOutputFlush) {
  EXPECT_EQ(std::bit_cast<uint32_t>(
                graphics_rounding::fma_f32(0x1.000002p0f, 0x1.fffffcp-1f, -1.0f, 0, 3, false)),
            0xa8800000u);
  EXPECT_EQ(
      std::bit_cast<uint32_t>(graphics_rounding::fma_f32(-0x1p-126f, 0.5f, -0.0f, 0, 1, false)),
      0x80000000u);
}

TEST(Gfx10Interpolation, Arithmetic) {
  using Call = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                       const uint32_t *const *, const uint32_t *const *);
  const Call calls[] = {rj_arith_v_interp_mov_f32_w32_gfx10,  rj_arith_v_interp_p1_f32_w32_gfx10,
                        rj_arith_v_interp_p2_f32_w32_gfx10,   rj_arith_v_interp_p1ll_f16_w32_gfx10,
                        rj_arith_v_interp_p1lv_f16_w32_gfx10, rj_arith_v_interp_p2_f16_w32_gfx10,
                        rj_arith_v_interp_p1_f32_w32_gfx1030, rj_arith_v_interp_p2_f32_w32_gfx1030};
  const bool qualified[] = {true, false, false, true, true, true, true, true};
  std::minstd_rand random;
  for (int op = 0; op < 8; ++op) {
    alignas(64) uint32_t a[32], b[32], c[32], reference[32], output[32];
    for (int lane = 0; lane < 32; ++lane) {
      a[lane] = test::random_word(random);
      b[lane] = test::random_word(random);
      c[lane] = test::random_word(random);
    }
    a[3] = 0x7c007f80;
    b[5] = 0x7fc12345;
    c[7] = 0x80000000;
    const uint32_t *ap = a, *bp = b, *cp = c;
    for (uint64_t semantics : test::semantics_modes()) {
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        for (uint64_t cpu : test::supported_cpu_levels()) {
          SCOPED_TRACE(testing::Message()
                       << op << ":" << semantics << ":" << rounding << ":" << cpu);
          const uint64_t flags = semantics | (uint64_t(rounding) << 24);
          uint32_t *ref = reference, *out = output;
          std::fill_n(reference, 32, 0xdeadbeef);
          std::fill_n(output, 32, 0xdeadbeef);
          int expected = RJ_ARITH_SUCCESS;
          if (qualified[op]) {
            if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
              expected = RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
            }
          } else if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
                     semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
            expected = RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
          }
          ASSERT_EQ(calls[op](flags, 0xaaaaaaaa, 0, &ref, &ap, &bp, &cp), expected);
          ASSERT_EQ(calls[op](flags | cpu, 0xaaaaaaaa, 0, &out, &ap, &bp, &cp), expected);
          // Loose may differ in intermediate rounding and NaN payloads across CPU paths.
          const bool exact_path = qualified[op] ? semantics != RJ_ARITH_SEMANTICS_LOOSE
                                                : semantics == RJ_ARITH_SEMANTICS_COMPATIBILITY;
          const auto expect_result = [&](uint32_t actual, uint32_t value, bool written) {
            if (written && op != 0 && !exact_path) {
              if (op == 5) {
                EXPECT_EQ(actual & 0xffff0000U, value & 0xffff0000U);
                test::expect_f32(std::bit_cast<uint32_t>(test::f16_value(uint16_t(actual))),
                                 test::f16_value(uint16_t(value)), RJ_ARITH_SEMANTICS_LOOSE,
                                 /*atol=*/0x1p-24f, /*rtol=*/1e-3f);
              } else {
                test::expect_f32(actual, std::bit_cast<float>(value), RJ_ARITH_SEMANTICS_LOOSE,
                                 /*atol=*/1e-44f, /*rtol=*/2e-7f);
              }
            } else {
              EXPECT_EQ(actual, value);
            }
          };
          for (int lane = 0; lane < 32; ++lane) {
            expect_result(output[lane], reference[lane],
                          expected == RJ_ARITH_SUCCESS && ((0xaaaaaaaaU >> lane) & 1));
          }
          std::copy_n(a, 32, output);
          const uint32_t *alias = output;
          ASSERT_EQ(calls[op](flags | cpu, 0xaaaaaaaa, 0, &out, &alias, &bp, &cp), expected);
          for (int lane = 0; lane < 32; ++lane) {
            const bool written = expected == RJ_ARITH_SUCCESS && ((0xaaaaaaaaU >> lane) & 1);
            uint32_t value = reference[lane];
            if (op == 5) {
              value = (a[lane] & 0xffff0000U) | (value & 0xffffU);
            }
            expect_result(output[lane], written ? value : a[lane], written);
          }
        }
      }
    }
  }
}
// Guest rounding must not become host rounding, including the atomic exact-zero path.
TEST(Gfx10InterpolationModel, ExplicitRoundingPreservesHostControls) {
  ASSERT_EQ(std::fegetround(), FE_TONEAREST);
#if defined(__x86_64__)
  const uint32_t controls = _mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK);
#endif
  const float tiny = std::bit_cast<float>(1u);
  for (uint32_t mode = 0; mode < 4; ++mode) {
    SCOPED_TRACE(mode);
    EXPECT_EQ(std::bit_cast<uint32_t>(graphics_rounding::add_f32(1.0f, tiny, mode)),
              mode == 1 ? 0x3f800001u : 0x3f800000u);
    EXPECT_EQ(std::bit_cast<uint32_t>(graphics_rounding::multiply_f32(tiny, 0.5f, mode)),
              mode == 1 ? 1u : 0u);
    EXPECT_EQ(std::bit_cast<uint32_t>(
                  graphics_rounding::multiply_f32(std::bit_cast<float>(0x7f7fffffu), 2.0f, mode)),
              mode <= 1 ? 0x7f800000u : 0x7f7fffffu);
    EXPECT_EQ(
        std::bit_cast<uint32_t>(graphics_rounding::fma_f32(1.0f, 1.0f, -1.0f, mode, 3, false)),
        mode == 2 ? 0x80000000u : 0u);
    EXPECT_EQ(std::fegetround(), FE_TONEAREST);
  }
#if defined(__x86_64__)
  // Ordinary arithmetic is allowed to raise sticky flags; compare controls only.
  EXPECT_EQ(_mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK), controls);
#endif
}

} // namespace

// Directed guest rounding remains observable even when Loose uses native arithmetic.
TEST(Gfx10Interpolation, LooseDirectedHalfOverflow) {
  for (auto cpu : test::supported_cpu_levels()) {
    uint32_t a[32]{0x3c00}, b[32]{std::bit_cast<uint32_t>(65520.f)}, c[32]{}, d[32]{};
    const uint32_t *ap = a, *bp = b, *cp = c;
    uint32_t *dp = d;
    d[0] = 0xdeadbeefU;
    ASSERT_EQ(
        rj_arith_v_interp_p2_f16_w32_gfx10(cpu | RJ_ARITH_SEMANTICS_LOOSE | RJ_ARITH_FP_ROUND_ZERO,
                                           1, 0, &dp, &ap, &bp, &cp),
        RJ_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xdead7bffU);
    EXPECT_EQ(d[1], 0U);
  }
}

// Hardware-captured vectors from AMD Radeon RX 6800 XT (gfx1030, hw-gfx1030.bin)
// and AMD Radeon RX 5700 XT (gfx1010, hw-gfx1010.bin) across non-uniform lanes,
// Wave32/Wave64, and all supported CPU tiers (BASELINE, AVX2 V3, AVX-512 V4).
TEST(Gfx10Interpolation, Rdna2FusedF32HardwareCaptures) {
  // Provenance: hw-gfx1030.bin (RX 6800 XT, IEEE=1). Non-uniform lanes mix fused
  // rounding, denormal preservation/flushing, den*Inf, 0*Inf+NaN, and multi-NaN.
  struct Case {
    bool p2;
    uint64_t fp_flags;
    uint64_t mode;
    uint32_t a, b, c, expected;
  };
  constexpr uint64_t kKeepIeee = RJ_ARITH_FP_IEEE_MODE;
  constexpr uint64_t kFlushIeee = RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                  RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  constexpr uint64_t kRtzKeepIeee = RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_ZERO;
  constexpr uint64_t kFlushNoIeee =
      RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  constexpr std::array<Case, 16> cases{{
      // P1_F32 MODE 0xf0: fused FMA differs from unfused gfx1010 (0x4080cd0c, 0x48adb9c8).
      {false, kKeepIeee, 0, 0x00800001u, 0x7f7fffffu, 0x3ccd0c7du, 0x4080cd0du},
      {false, kKeepIeee, 0, 0xdc6889f6u, 0xabbf40bdu, 0x3eaaaaabu, 0x48adb9c7u},
      {false, kKeepIeee, 0, 0x3e4a5c92u, 0x3ee14610u, 0x3e2cc8f6u, 0x3e82e92bu},
      // P1_F32 MODE 0xf0 vs 0x00: denormal input & den*Inf preserved vs flushed.
      {false, kKeepIeee, 0, 0x00000001u, 0x4b8c5f5au, 0x00800001u, 0x014c5f5au},
      {false, kFlushIeee, 0, 0x00000001u, 0x4b8c5f5au, 0x00800001u, 0x00800001u},
      {false, kKeepIeee, 0, 0x00000001u, 0x7f800000u, 0x00800001u, 0x7f800000u},
      {false, kFlushIeee, 0, 0x00000001u, 0x7f800000u, 0x00800001u, 0xffc00000u},
      // P1_F32 MODE 0xf3 (RTZ): fused tiny negative product subtracts 1 ULP from P0.
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x17585364u, 0x3f91a79bu, 0x3f91a79au},
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x7f7fffffu, 0x3f91a79bu, 0xd73d428eu},
      // P2_F32 MODE 0xf0 & 0xf3: fused rounding, 0*Inf+NaN -> 0xffc00000, A > B > C NaN.
      {true, kKeepIeee, 0, 0x3ee4b54cu, 0x3eaf4e9bu, 0x3ccd0c7du, 0x3e363fb8u},
      {true, kRtzKeepIeee, 0, 0x3c1dd7a0u, 0x8d8840ceu, 0x00800001u, 0x8a2804f3u},
      {true, kKeepIeee, 0, 0x00000000u, 0x7f800000u, 0xffc00001u, 0xffc00000u},
      {true, kKeepIeee, 0, 0x3e5dc3acu, 0x7f800001u, 0xffc00001u, 0x7fc00001u},
      // RX 6800 XT silicon probes: IEEE=0 sNaN preservation, VOP3 OMOD/CLAMP/NEG_B/DX10_CLAMP.
      {false, kFlushNoIeee, 0, 0x7f800001u, 0x3f800000u, 0x3f800000u, 0x7f800001u},
      {false, kFlushNoIeee, RJ_ARITH_ALU_OMOD_2 | RJ_ARITH_ALU_CLAMP, 0x3e800000u, 0x3f800000u,
       0x3e800000u, 0x3f800000u},
      {false, kKeepIeee | RJ_ARITH_FP_DX10_CLAMP_OFF, RJ_ARITH_ALU_CLAMP, 0x3f800000u, 0x3f800000u,
       0x7fc00001u, 0x7fc00001u},
  }};

  for (uint64_t semantics : test::hardware_semantics()) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (const auto &tc : cases) {
        alignas(64) uint32_t a[64], b[64], c[64], d[64];
        for (int lane = 0; lane < 64; ++lane) {
          // Non-uniform lanes across both Wave64 halves.
          const bool use_case = (lane % 5) == 0 || lane == 31 || lane == 63;
          a[lane] = use_case ? tc.a : 0x3f800000u + uint32_t(lane << 16);
          b[lane] = use_case ? tc.b : 0x3f000000u;
          c[lane] = use_case ? tc.c : 0x40000000u;
          d[lane] = 0xcafebabeu;
        }
        const uint32_t *ap = a, *bp = b, *cp = c;
        uint32_t *dp = d;
        const uint64_t flags = cpu | semantics | tc.fp_flags;
        const uint64_t mask64 = 0x8000000180000421ULL;
        const auto call32 =
            tc.p2 ? rj_arith_v_interp_p2_f32_w32_gfx1030 : rj_arith_v_interp_p1_f32_w32_gfx1030;
        const auto call64 =
            tc.p2 ? rj_arith_v_interp_p2_f32_w64_gfx1030 : rj_arith_v_interp_p1_f32_w64_gfx1030;
        ASSERT_EQ(call64(flags, mask64, tc.mode, &dp, &ap, &bp, &cp), RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xcafebabeu);
          } else if ((lane % 5) == 0 || lane == 31 || lane == 63) {
            EXPECT_EQ(d[lane], tc.expected) << "lane=" << lane << " cpu=" << cpu;
          } else {
            // Lane 32 is active and ordinary: 1.25 * 0.5 + 2 = 2.625.
            ASSERT_EQ(lane, 32);
            EXPECT_EQ(d[lane], tc.mode & RJ_ARITH_ALU_CLAMP ? 0x3f800000u : 0x40280000u);
          }
        }
        std::fill_n(d, 32, 0xdeadbeefu);
        ASSERT_EQ(call32(flags, uint32_t(mask64), tc.mode, &dp, &ap, &bp, &cp), RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xdeadbeefu);
          } else if ((lane % 5) == 0 || lane == 31) {
            EXPECT_EQ(d[lane], tc.expected) << "w32 lane=" << lane << " cpu=" << cpu;
          }
        }
        // Mode 3 must be rejected without touching D.
        std::fill_n(d, 64, 0x13579bdfu);
        EXPECT_EQ(call64(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | tc.fp_flags,
                         mask64, tc.mode, &dp, &ap, &bp, &cp),
                  RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        EXPECT_EQ(d[0], 0x13579bdfu);
      }
    }
  }
}

// MOV ignores encoded CLAMP/OMOD in every semantics mode. Hardware capture:
// scratch/interp-modifiers-audit-1202, gfx1010/gfx1030, input 2.0 -> 2.0.
TEST(Gfx10Interpolation, MovIgnoresOutputModifiersIncludingLoose) {
  uint32_t a[32], b[32]{}, c[32]{}, d[32];
  std::fill_n(a, 32, 0x40000000u);
  const uint32_t *ap = a, *bp = b, *cp = c;
  uint32_t *dp = d;
  for (uint64_t semantics : {RJ_ARITH_SEMANTICS_COMPATIBILITY, RJ_ARITH_SEMANTICS_LOOSE,
                             RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (uint64_t modifiers : {uint64_t(RJ_ARITH_ALU_CLAMP), uint64_t(RJ_ARITH_ALU_OMOD_2),
                                 uint64_t(RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_2)}) {
        std::fill_n(d, 32, 0xdeadbeefu);
        ASSERT_EQ(rj_arith_v_interp_mov_f32_w32_gfx10(cpu | semantics |
                                                          RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                                      0x80000001u, modifiers, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], lane == 0 || lane == 31 ? 0x40000000u : 0xdeadbeefu);
        }
      }
    }
  }
}

// Hardware-captured vectors for shared gfx10 MOV and F16 stages (bit-identical on
// RX 5700 XT gfx1010 and RX 6800 XT gfx1030 in hw-gfx1010.bin / hw-gfx1030.bin).
TEST(Gfx10Interpolation, SharedF16AndMovHardwareCaptures) {
  for (uint64_t semantics : test::hardware_semantics()) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      // 1. V_INTERP_MOV_F32: raw bitwise copy ignoring denorm FTZ, IEEE, OMOD, and CLAMP
      //    (verified on RX 6800 XT silicon).
      {
        alignas(64) uint32_t a[64], b[64]{}, c[64]{}, d[64];
        const uint32_t mov_words[4] = {0x00000001u, 0x7f800001u, 0x40000000u, 0x7fc00001u};
        for (int lane = 0; lane < 64; ++lane) {
          a[lane] = mov_words[lane & 3];
          d[lane] = 0x55555555u;
        }
        const uint32_t *ap = a, *bp = b, *cp = c;
        uint32_t *dp = d;
        const uint64_t flags = cpu | semantics | RJ_ARITH_FP_IEEE_MODE |
                               RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
                               RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        const uint64_t mode = RJ_ARITH_ALU_OMOD_2 | RJ_ARITH_ALU_CLAMP;
        ASSERT_EQ(rj_arith_v_interp_mov_f32_w64_gfx10(flags, ~0ULL, mode, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], mov_words[lane & 3]);
        }
        EXPECT_EQ(rj_arith_v_interp_mov_f32_w32_gfx10(
                      cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, ~0U, mode, &dp, &ap,
                      &bp, &cp),
                  RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      }

      // 2. V_INTERP_P1LL_F16 lo/hi and V_INTERP_P1LV_F16 with non-uniform lanes.
      {
        alignas(64) uint32_t a[64], b[64], c[64], d[64];
        // Provenance: hw-gfx1030.bin / hw-gfx1010.bin MODE 0xf0 it=23 l=6 & it=39 l=2.
        for (int lane = 0; lane < 64; ++lane) {
          if (lane & 1) {
            a[lane] = 0x7e003800u;
            b[lane] = 0x3c576060u;
            c[lane] = 0x04014223u;
          } else {
            a[lane] = 0x00014e4au;
            b[lane] = 0x3cabcd6eu;
            c[lane] = 0xfe018e37u;
          }
          d[lane] = 0;
        }
        const uint32_t *ap = a, *bp = b, *cp = c;
        uint32_t *dp = d;
        const uint64_t flags =
            cpu | semantics | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16;
        ASSERT_EQ(rj_arith_v_interp_p1ll_f16_w64_gfx10(flags, ~0ULL, 0, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x4044cbb0u : 0x3f06f663u);
        }
        ASSERT_EQ(rj_arith_v_interp_p1ll_f16_w64_gfx10(flags, ~0ULL, RJ_ARITH_ALU_HIGH_A, &dp, &ap,
                                                       &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x7fc00000u : 0xffc02000u);
        }

        // V_INTERP_P1LV_F16 high with NEG_B | ABS_C (RX 6800 XT probe: 2*(-3) + |-1| = -5).
        std::fill_n(a, 64, 0x40003c00u);
        std::fill_n(b, 64, 0x40400000u);
        std::fill_n(c, 64, 0xbc004400u);
        ASSERT_EQ(rj_arith_v_interp_p1lv_f16_w64_gfx10(
                      flags, ~0ULL, RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_ABS_C,
                      &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], 0xc0a00000u);
        }
      }

      // 3. V_INTERP_P2_F16: NaN priority (hw-gfx1030/1010.bin), output FTZ threshold
      //    (RX 6800 XT silicon), FP16_OVFL, and unselected half preservation.
      {
        alignas(64) uint32_t a[64], b[64], c[64], d[64];
        // Even lanes: it=39 l=17 (a_lo=0x7d46 sNaN beats b=0xffc00001 -> 0x7f46).
        // Odd lanes:  it=1  l=29 (a_lo=0x7c01 sNaN beats b=0x7fc00000 -> 0x7e01).
        for (int lane = 0; lane < 64; ++lane) {
          a[lane] = (lane & 1) ? 0x468f7c01u : 0x38007d46u;
          b[lane] = (lane & 1) ? 0x7fc00000u : 0xffc00001u;
          c[lane] = (lane & 1) ? 0x40dda000u : 0x404f0aabu;
          d[lane] = 0xa5a50000u | uint32_t(lane);
        }
        const uint32_t *ap = a, *bp = b, *cp = c;
        uint32_t *dp = d;
        const uint64_t flags =
            cpu | semantics | RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16;
        ASSERT_EQ(rj_arith_v_interp_p2_f16_w64_gfx10(flags, ~0ULL, 0, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0xa5a57e01u : 0xa5a57f46u);
        }

        // Output FTZ boundary on RX 6800 XT: RNE flushes 2^-14 - 2^-25 (0x387fe000) to 0
        // and keeps 2^-14 - 2^-26 (0x387ff000) as 0x0400; RTP flushes 0x387fe000 and keeps
        // 0x387fe001 as 0x0400.
        std::fill_n(a, 32, 0x00003c00u);
        std::fill_n(c, 32, 0u);
        for (int lane = 0; lane < 32; ++lane) {
          b[lane] = (lane & 1) ? 0x387ff000u : 0x387fe000u;
          d[lane] = 0x12340000u;
        }
        ASSERT_EQ(rj_arith_v_interp_p2_f16_w32_gfx10(flags | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                                     ~0U, 0, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x12340400u : 0x12340000u);
        }
        for (int lane = 0; lane < 32; ++lane) {
          b[lane] = (lane & 1) ? 0x387fe001u : 0x387fe000u;
          d[lane] = 0x12340000u;
        }
        ASSERT_EQ(rj_arith_v_interp_p2_f16_w32_gfx10(flags | RJ_ARITH_FP_ROUND_UP |
                                                         RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                                     ~0U, 0, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x12340400u : 0x12340000u);
        }

        // FP16_OVFL saturates 65536.0 to 0x7bff and HIGH_D preserves the low half.
        std::fill_n(b, 32, 0x47800000u);
        std::fill_n(d, 32, 0x00005678u);
        ASSERT_EQ(rj_arith_v_interp_p2_f16_w32_gfx10(flags | RJ_ARITH_FP16_OVFL, ~0U,
                                                     RJ_ARITH_ALU_HIGH_D, &dp, &ap, &bp, &cp),
                  RJ_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], 0x7bff5678u);
        }
      }
    }
  }
}
