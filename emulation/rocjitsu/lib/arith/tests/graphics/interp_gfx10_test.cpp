// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Preserve the imported gfx10 rounding model and exercise wave-level dispatch/aliasing.
#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/integer.h"
#include "common/semantics.h"
#include "rj_arith/rj_arith.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif
#include <gtest/gtest.h>
#include <random>
#include <span>

namespace {
using namespace rocjitsu::arith;

template <auto Fn, typename Mask>
int gfx1030_with_status(uint64_t flags, Mask mask, uint64_t mode, uint32_t *d, const uint32_t *a,
                        const uint32_t *b, const uint32_t *c) {
  uint32_t status = 0;
  return Fn(flags, mask, mode, d, a, b, c, &status);
}

// RX 6800 XT, archived row 357. P2 underflows while its rounded result
// remains subnormal. D aliases the slope in the highest active lane.
TEST(Gfx10Interpolation, Gfx1030FusedUnderflowStatus) {
  for (uint64_t cpu : test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    uint32_t slope[64]{}, coord[64]{}, origin[64]{};
    uint32_t *d = slope;
    const uint32_t *a = slope, *b = coord, *c = origin;
    slope[0] = 0x7f80002a;
    slope[63] = 0x00800001;
    coord[63] = 0x3f000000;
    // A non-INVALID sticky seed keeps an INVALID leak from inactive lane 0 visible.
    uint32_t status = RJ_INTERNAL_ARITH_EXCEPTION_INT_DIV0;
    const uint64_t flags =
        cpu | policy | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
    ASSERT_EQ(
        rj_internal_arith_v_interp_p2_f32_w64_gfx1030(flags, 1ULL << 63, 0, d, a, b, c, &status),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(slope[63], 0x00400000u);
    EXPECT_EQ(slope[0], 0x7f80002au);
    EXPECT_EQ(status, 0x70u);
    slope[63] = 0x00800001;
    const int rc =
        rj_internal_arith_v_interp_p2_f32_w64_gfx1030(flags, 1ULL << 63, 0, d, a, b, c, nullptr);
    EXPECT_EQ(rc, RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(slope[63], 0x00800001u);
  }
}

// An early ordinary lane raises INEXACT. The top lane must still contribute
// its independent cause after a dense batch of ordinary lanes.
TEST(Gfx10Interpolation, DenseFusedStatusIncludesExceptionalTail) {
  for (auto cpu : test::supported_cpu_levels()) {
    for (uint32_t input : {0x7f800001u, 0x00800001u, 0x7f7fffffu}) {
      uint32_t slope[64], coord[64], origin[64];
      for (unsigned lane = 0; lane < 64; ++lane) {
        slope[lane] = 0x3f800001u;
        coord[lane] = 0x3f800001u;
        origin[lane] = 0x3f800000u;
      }
      slope[63] = input;
      coord[63] = input == 0x00800001u ? 0x3f000000u : 0x40000000u;
      origin[63] = 0;
      const uint32_t cause = input == 0x00800001u   ? RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW
                             : input == 0x7f7fffffu ? RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW
                                                    : RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
      const uint32_t *a = slope, *b = coord, *c = origin;
      uint32_t *d = slope, status = 0x80;
      ASSERT_EQ(rj_internal_arith_v_interp_p2_f32_w64_gfx1030(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                        RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                    UINT64_MAX, 0, d, a, b, c, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80u | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT | cause);
      EXPECT_EQ(slope[0], 0x40000001u);
    }
  }
}

// Wave64 uses both halves of EXEC and retains the shared half-source selector.
TEST(Gfx10Interpolation, Wave64) {
  using Call = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *, const uint32_t *, const uint32_t *,
                       const uint32_t *);
  const Call calls[] = {
      rj_internal_arith_v_interp_mov_f32_w64_gfx10,
      rj_internal_arith_v_interp_p1_f32_w64_gfx10,
      rj_internal_arith_v_interp_p2_f32_w64_gfx10,
      rj_internal_arith_v_interp_p1ll_f16_w64_gfx10,
      rj_internal_arith_v_interp_p1lv_f16_w64_gfx10,
      rj_internal_arith_v_interp_p2_f16_w64_gfx10,
      rj_internal_arith_v_interp_p1_f32_w64_gfx1010,
      rj_internal_arith_v_interp_p2_f32_w64_gfx1010,
      gfx1030_with_status<rj_internal_arith_v_interp_p1_f32_w64_gfx1030, uint64_t>,
      gfx1030_with_status<rj_internal_arith_v_interp_p2_f32_w64_gfx1030, uint64_t>};
  for (int op = 0; op < 10; ++op) {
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
        const uint64_t mode = (is_half ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0) |
                              (is_p2_half ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0) |
                              (negative ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0);
        ASSERT_EQ(calls[op](cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, exec_mask,
                            mode, d, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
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

// VOP3 modifies LDS coefficients and implicit addends on both gfx1010 and gfx1030.
TEST(Gfx10Interpolation, CoefficientAndImplicitAddendModifiers) {
  constexpr uint32_t mask = 0x80000001;
  constexpr uint64_t signs = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_C;
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (uint64_t semantics : test::hardware_semantics()) {
      const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
      uint32_t a[32], b[32], c[32];
      std::fill_n(a, 32, 0xff800123u);
      std::fill_n(b, 32, 0x3f800000u);
      std::fill_n(c, 32, 0x3f000000u);
      ASSERT_EQ(rj_internal_arith_v_interp_mov_f32_w32_gfx10(
                    flags, mask, signs | RJ_INTERNAL_ARITH_ALU_CLAMP, a, a, b, c),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[31], 0x7f800123u);
      EXPECT_EQ(a[1], 0xff800123u);
      for (auto call :
           {rj_internal_arith_v_interp_p2_f32_w32_gfx1010,
            gfx1030_with_status<rj_internal_arith_v_interp_p2_f32_w32_gfx1030, uint32_t>}) {
        std::fill_n(a, 32, 0xbf400000u);
        std::fill_n(c, 32, 0x3f000000u);
        ASSERT_EQ(call(flags, mask, signs, c, a, b, c), RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(c[31], 0x3e800000u);
        EXPECT_EQ(c[1], 0x3f000000u);
      }
      // The scaled half goes to the selected half of the aliased destination.
      std::fill_n(a, 32, 0xba001234u);
      std::fill_n(c, 32, 0x3f000000u);
      constexpr uint64_t mode = signs | RJ_INTERNAL_ARITH_ALU_HIGH_A |
                                RJ_INTERNAL_ARITH_ALU_HIGH_D | RJ_INTERNAL_ARITH_ALU_OMOD_2 |
                                RJ_INTERNAL_ARITH_ALU_CLAMP;
      ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w32_gfx10(flags, mask, mode, a, a, b, c),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(a[31], 0x38001234u);
      EXPECT_EQ(a[1], 0xba001234u);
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
  const uint64_t mode = RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_ABS_C;
  for (uint64_t semantics : test::hardware_semantics()) {
    const uint64_t flags = semantics | RJ_INTERNAL_ARITH_FP_ROUND_DOWN;
    for (uint64_t cpu : test::supported_cpu_levels()) {
      std::fill_n(actual, 32, 0xa5a50000u);
      ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w32_gfx10(flags | cpu, ~0U, mode, dp, ap, bp, cp),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(actual[lane], 0xa5a57fc2u);
      }
    }
  }
}

// P2 computes slope * coordinate + addend. The expected VGPR words are in
// guest rounding order: nearest-even, up, down, toward zero.
struct P2Case {
  uint32_t slope, coordinate, addend;
  uint32_t expected[4];
};

// Put different cases in adjacent lanes and exercise every supported CPU level.
void check_p2(auto call, std::span<const P2Case> cases, uint64_t flags, uint64_t modifiers = 0) {
  uint32_t a[32], b[32], c[32], d[32];
  for (int lane = 0; lane < 32; ++lane) {
    const auto &input = cases[lane % cases.size()];
    a[lane] = input.slope;
    b[lane] = input.coordinate;
    c[lane] = input.addend;
  }
  const uint32_t *ap = a, *bp = b, *cp = c;
  uint32_t *dp = d;
  ASSERT_EQ(std::fegetround(), FE_TONEAREST);
#if defined(__x86_64__)
  // MXCSR also controls denormal flushing and exception masks. Sticky flags may change.
  const auto host_controls = _mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK);
#endif
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      // Loose may use native nearest arithmetic, but honors directed guest rounding.
      for (unsigned rounding = semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? 1 : 0; rounding < 4;
           ++rounding) {
        SCOPED_TRACE(testing::Message()
                     << "cpu=" << cpu << " semantics=" << semantics << " rounding=" << rounding);
        std::fill_n(d, 32, 0xdeadU); // A zero result must overwrite the low half.
        ASSERT_EQ(call(cpu | semantics | flags | (uint64_t(rounding) << 24), ~0u, modifiers, dp, ap,
                       bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(std::fegetround(), FE_TONEAREST);
#if defined(__x86_64__)
        EXPECT_EQ(_mm_getcsr() & ~uint32_t(_MM_EXCEPT_MASK), host_controls);
#endif
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], cases[lane % cases.size()].expected[rounding]) << "lane=" << lane;
        }
      }
    }
  }
}

TEST(Gfx10Interpolation, FusedF32Rounding) {
  constexpr P2Case cases[] = {
      // A halfway sum and a much smaller addend both advance 1 only when rounding up.
      {0x3f800000, 0x3f800000, 0x33800000, {0x3f800000, 0x3f800001, 0x3f800000, 0x3f800000}},
      {0x3f800000, 0x3f800000, 1, {0x3f800000, 0x3f800001, 0x3f800000, 0x3f800000}},
      {0x3f800000, 0x3f800000, 0xbf800000, {0, 0, 0x80000000, 0}},
      {0x80000000, 0x3f800000, 0x80000000, {0x80000000, 0x80000000, 0x80000000, 0x80000000}},
      // Rounding the product before the addition would erase the -2^-46 residual.
      {0x3f800001, 0x3f7ffffe, 0xbf800000, {0xa8800000, 0xa8800000, 0xa8800000, 0xa8800000}},
      {1, 0x3f000000, 0, {0, 1, 0, 0}},
      {0x7f7fffff, 0x40000000, 0, {0x7f800000, 0x7f800000, 0x7f7fffff, 0x7f7fffff}},
  };
  constexpr auto call =
      gfx1030_with_status<rj_internal_arith_v_interp_p2_f32_w32_gfx1030, uint32_t>;
  check_p2(call, cases, 0);
  // The product -2^-126 * 0.5 flushes to negative zero.
  constexpr P2Case flush[] = {
      {0x80800000, 0x3f000000, 0x80000000, {0x80000000, 0x80000000, 0x80000000, 0x80000000}},
  };
  check_p2(call, flush, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
}

TEST(Gfx10Interpolation, MixedF16CancellationAndUnderflow) {
  // The slope is FP16; the FP32 coordinate and addend can cancel across the
  // full FP32 range. Opposite signs give -0 only when rounding down.
  constexpr P2Case cases[] = {
      {0x8000, 0x3f800000, 0x80000000, {0x8000, 0x8000, 0x8000, 0x8000}},
      {0x3c00, 0x80000000, 0x80000000, {0x8000, 0x8000, 0x8000, 0x8000}},
      {0, 0xbf800000, 0, {0, 0, 0x8000, 0}},
      {0x8000, 0x80000000, 0, {0, 0, 0, 0}},
      {0x3c00, 0x7f7fffff, 0xff7fffff, {0, 0, 0x8000, 0}},
      {0x3800, 0x00800000, 0x80400000, {0, 0, 0x8000, 0}},
      {0x3c00, 1, 0x80000001, {0, 0, 0x8000, 0}},
      // 65520 is halfway beyond the largest finite FP16 value.
      {0x3c00, std::bit_cast<uint32_t>(65520.f), 0, {0x7c00, 0x7c00, 0x7bff, 0x7bff}},
  };
  constexpr P2Case clamped[] = {
      {0x8000, 0x3f800000, 0x80000000, {0, 0, 0, 0}},
      {0x3c00, 1, 0x80000001, {0, 0, 0, 0}},
  };
  // Multiplying the smallest subnormal in each input format gives a nonzero
  // product. Directed rounding can return the smallest signed FP16 subnormal.
  constexpr P2Case tiny[] = {
      {1, 1, 0, {0, 1, 0, 0}},
      {0x8001, 1, 0, {0x8000, 0x8000, 0x8001, 0x8000}},
  };
  constexpr auto call = rj_internal_arith_v_interp_p2_f16_w32_gfx10;
  constexpr uint64_t flags = RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16;
  check_p2(call, cases, flags);
  check_p2(call, clamped, flags, RJ_INTERNAL_ARITH_ALU_CLAMP);
  check_p2(call, tiny, flags);
}

TEST(Gfx10Interpolation, Arithmetic) {
  using Call = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *, const uint32_t *,
                       const uint32_t *);
  const Call calls[] = {
      rj_internal_arith_v_interp_mov_f32_w32_gfx10,
      rj_internal_arith_v_interp_p1_f32_w32_gfx10,
      rj_internal_arith_v_interp_p2_f32_w32_gfx10,
      rj_internal_arith_v_interp_p1ll_f16_w32_gfx10,
      rj_internal_arith_v_interp_p1lv_f16_w32_gfx10,
      rj_internal_arith_v_interp_p2_f16_w32_gfx10,
      rj_internal_arith_v_interp_p1_f32_w32_gfx1010,
      rj_internal_arith_v_interp_p2_f32_w32_gfx1010,
      gfx1030_with_status<rj_internal_arith_v_interp_p1_f32_w32_gfx1030, uint32_t>,
      gfx1030_with_status<rj_internal_arith_v_interp_p2_f32_w32_gfx1030, uint32_t>};
  const bool qualified[] = {true, false, false, true, true, true, true, true, true, true};
  std::minstd_rand random;
  for (int op = 0; op < 10; ++op) {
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
          int expected = RJ_INTERNAL_ARITH_SUCCESS;
          if (!qualified[op] &&
              (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
               semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT)) {
            expected = RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
          }
          ASSERT_EQ(calls[op](flags, 0xaaaaaaaa, 0, ref, ap, bp, cp), expected);
          ASSERT_EQ(calls[op](flags | cpu, 0xaaaaaaaa, 0, out, ap, bp, cp), expected);
          // Loose may differ in intermediate rounding and NaN payloads across CPU paths.
          const bool exact_path =
              qualified[op] ? semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE : false;
          const auto expect_result = [&](uint32_t actual, uint32_t value, bool written) {
            if (written && op != 0 && !exact_path) {
              if (op == 5) {
                EXPECT_EQ(actual & 0xffff0000U, value & 0xffff0000U);
                test::expect_f32(std::bit_cast<uint32_t>(test::f16_value(uint16_t(actual))),
                                 test::f16_value(uint16_t(value)),
                                 RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                 /*atol=*/0x1p-24f, /*rtol=*/1e-3f);
              } else {
                test::expect_f32(actual, std::bit_cast<float>(value),
                                 RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                 /*atol=*/1e-44f, /*rtol=*/2e-7f);
              }
            } else {
              EXPECT_EQ(actual, value);
            }
          };
          for (int lane = 0; lane < 32; ++lane) {
            expect_result(output[lane], reference[lane],
                          expected == RJ_INTERNAL_ARITH_SUCCESS && ((0xaaaaaaaaU >> lane) & 1));
          }
          std::copy_n(a, 32, output);
          const uint32_t *alias = output;
          ASSERT_EQ(calls[op](flags | cpu, 0xaaaaaaaa, 0, out, alias, bp, cp), expected);
          for (int lane = 0; lane < 32; ++lane) {
            const bool written =
                expected == RJ_INTERNAL_ARITH_SUCCESS && ((0xaaaaaaaaU >> lane) & 1);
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
// RX 5700 XT gfx1010, scratch/interp-modifiers-audit-1202/gfx1010.bin:
// MODE 0xf0, value 0, lane 0, P1/P2: 2*1+0 with OMOD 2/4/0.5 -> 4/8/1.
// This guest MODE preserves denormals, but interpolation's OMOD gate ignores it.
TEST(Gfx10Interpolation, Rdna1OutputModifiersHardwareCaptures) {
  uint32_t a[64], b[64], c[64]{}, d[64];
  std::fill_n(a, 64, 0x40000000u);
  std::fill_n(b, 64, 0x3f800000u);
  const uint32_t *ap = a, *bp = b, *cp = c;
  uint32_t *dp = d;
  using Call = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *, const uint32_t *, const uint32_t *,
                       const uint32_t *);
  const Call calls[] = {rj_internal_arith_v_interp_p1_f32_w64_gfx1010,
                        rj_internal_arith_v_interp_p2_f32_w64_gfx1010};
  const uint32_t expected[] = {0x40800000u, 0x41000000u, 0x3f800000u};
  for (Call call : calls) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (uint64_t semantics :
           {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        for (bool ieee : {false, true}) {
          for (bool flush_output : {false, true}) {
            for (unsigned omod = 1; omod <= 3; ++omod) {
              std::fill_n(d, 64, 0xdeadbeefu);
              const uint64_t flags =
                  cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                  (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                  (flush_output ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
              ASSERT_EQ(call(flags, 0x8000000180000001ull, uint64_t(omod) << 6, dp, ap, bp, cp),
                        RJ_INTERNAL_ARITH_SUCCESS);
              // IEEE alone gates gfx1010 OMOD, including in Loose.
              const bool enabled = !ieee;
              for (int lane = 0; lane < 64; ++lane) {
                EXPECT_EQ(d[lane], ((0x8000000180000001ull >> lane) & 1)
                                       ? (enabled ? expected[omod - 1] : 0x40000000u)
                                       : 0xdeadbeefu);
              }
            }
          }
        }
      }
    }
  }
}

// Independent, exactly representable arithmetic witnesses: source ABS precedes NEG.
// Exercise AVX2 nearest, AVX2 directed, and AVX-512 rather than comparing each
// backend only with a scalar path that could share the same modifier mistake.
TEST(Gfx10InterpolationModel, Rdna1CoordinateAbsBeforeNeg) {
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (uint64_t semantics : test::hardware_semantics()) {
      for (uint64_t rounding : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_ROUND_DOWN)}) {
        for (bool negate : {false, true}) {
          for (bool p2 : {false, true}) {
            for (int wave : {32, 64}) {
              alignas(64) uint32_t a[64], b[64], c[64], d[64];
              std::fill_n(a, 64, 0x40000000u); // 2
              std::fill_n(b, 64, 0xc0400000u); // -3
              std::fill_n(c, 64, 0x3f800000u); // 1
              std::fill_n(d, 64, 0xdeadbeefu);
              const uint32_t *ap = a, *bp = b, *cp = c;
              uint32_t *dp = d;
              const uint64_t flags = cpu | semantics | rounding | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
              const uint64_t modifiers =
                  RJ_INTERNAL_ARITH_ALU_ABS_B | (negate ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0);
              const int status = wave == 32 ? (p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1010
                                                  : rj_internal_arith_v_interp_p1_f32_w32_gfx1010)(
                                                  flags, ~0u, modifiers, dp, ap, bp, cp)
                                            : (p2 ? rj_internal_arith_v_interp_p2_f32_w64_gfx1010
                                                  : rj_internal_arith_v_interp_p1_f32_w64_gfx1010)(
                                                  flags, ~0ull, modifiers, dp, ap, bp, cp);
              ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
              for (int lane = 0; lane < 64; ++lane) {
                EXPECT_EQ(d[lane], lane < wave ? (negate ? 0xc0a00000u : 0x40e00000u) : 0xdeadbeefu)
                    << cpu << '/' << rounding << '/' << negate << '/' << p2 << '/' << wave << '/'
                    << lane;
              }
            }
          }
        }
      }
    }
  }
}

// Model-derived witnesses, not hardware captures. MODE 0x3f0 requests preserved
// denormals, but gfx1010 exact interpolation flushes each input independently.
// Omitting coordinate flushing produces 0x00800000 in the first case; omitting
// addend flushing cancels the second case to a flushed zero.
TEST(Gfx10InterpolationModel, Rdna1CoordinateAndAddendInputFlush) {
  struct Case {
    uint32_t a, b, c, expected;
  };
  constexpr std::array<Case, 2> cases{{
      {0x40000000u, 0x00400000u, 0x00000000u, 0x00000000u},
      {0x00800000u, 0x3f800000u, 0x807fffffu, 0x00800000u},
  }};
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (uint64_t semantics : test::hardware_semantics()) {
      for (bool p2 : {false, true}) {
        for (int wave : {32, 64}) {
          alignas(64) uint32_t a[64], b[64], c[64], d[64];
          for (int lane = 0; lane < 64; ++lane) {
            const auto &tc = cases[lane % cases.size()];
            a[lane] = tc.a;
            b[lane] = tc.b;
            c[lane] = tc.c;
            d[lane] = 0xdeadbeefu;
          }
          const uint32_t *ap = a, *bp = b, *cp = c;
          uint32_t *dp = d;
          const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
          const int status = wave == 32 ? (p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1010
                                              : rj_internal_arith_v_interp_p1_f32_w32_gfx1010)(
                                              flags, ~0u, 0, dp, ap, bp, cp)
                                        : (p2 ? rj_internal_arith_v_interp_p2_f32_w64_gfx1010
                                              : rj_internal_arith_v_interp_p1_f32_w64_gfx1010)(
                                              flags, ~0ull, 0, dp, ap, bp, cp);
          ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
          for (int lane = 0; lane < 64; ++lane) {
            EXPECT_EQ(d[lane], lane < wave ? cases[lane % cases.size()].expected : 0xdeadbeefu)
                << cpu << '/' << p2 << '/' << wave << '/' << lane;
          }
        }
      }
    }
  }
}

// Loose keeps its fused arithmetic while applying the same gfx1010 OMOD gate.
// The exact product rounds to one before cancellation; the fused residual is -2^-46.
TEST(Gfx10InterpolationModel, Rdna1LooseFusedArithmeticWithOutputModifier) {
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (bool p2 : {false, true}) {
      uint32_t a[32], b[32], c[32], d[32];
      std::fill_n(a, 32, 0x3f800001u);
      std::fill_n(b, 32, 0x3f7ffffeu);
      std::fill_n(c, 32, 0xbf800000u);
      const uint32_t *ap = a, *bp = b, *cp = c;
      uint32_t *dp = d;
      const auto call = p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1010
                           : rj_internal_arith_v_interp_p1_f32_w32_gfx1010;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, ~0u, RJ_INTERNAL_ARITH_ALU_OMOD_2, dp,
                     ap, bp, cp),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (uint32_t value : d) {
        EXPECT_EQ(value, 0xa9000000u); // -2^-45 after mul:2.
      }
    }
  }
}

// RX 5700 XT, rdna-full-silicon-audit-1203/probe4_rdna1_mad_interp.hip,
// out4_gfx1010.txt section4B. Literal columns are RNE, RTP, RTN, RTZ.
// These isolate product/sum rounding and flushing; tiny products that IEEE
// subnormal rounding promotes to min_normal still flush unless 24-bit rounding
// with an unbounded exponent first promotes them to a normal value.
TEST(Gfx10Interpolation, Rdna1IsolatedProductAndSumHardwareCaptures) {
  struct Case {
    uint32_t a, b, c, expected[4];
  };
  const Case cases[] = {
      {0x00800000u, 0x3f800000u, 0x80800001u, {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u}},
      {0x3f7ffffeu, 0x00800001u, 0x00000000u, {0x00800000u, 0x00800000u, 0x00000000u, 0x00000000u}},
      {0x3f7ffffeu, 0x00800001u, 0x40490fdbu, {0x40490fdbu, 0x40490fdcu, 0x40490fdbu, 0x40490fdbu}},
      {0x00800000u, 0x3f7fffffu, 0x00000000u, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u}},
      {0x00800000u, 0x3f7fffffu, 0x40490fdbu, {0x40490fdbu, 0x40490fdbu, 0x40490fdbu, 0x40490fdbu}},
      {0xbf7ffffeu, 0x00800001u, 0x00000000u, {0x80800000u, 0x00000000u, 0x80800000u, 0x00000000u}},
      {0x80800000u, 0x3f7fffffu, 0x00000000u, {0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u}},
      {0x00800000u, 0x3f000000u, 0x00800000u, {0x00800000u, 0x00800000u, 0x00800000u, 0x00800000u}},
      {0x00800001u, 0x3f800000u, 0x80800000u, {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u}},
      {0xbf800001u, 0x3f000001u, 0x3f000000u, {0xb4000000u, 0xb4000000u, 0xb4400000u, 0xb4000000u}},
      {0xbf800000u, 0x3f800000u, 0xb3800000u, {0xbf800000u, 0xbf800000u, 0xbf800001u, 0xbf800000u}},
  };
  constexpr int count = sizeof(cases) / sizeof(cases[0]);
  for (uint64_t cpu : test::supported_cpu_levels()) {
    for (uint64_t semantics : test::hardware_semantics()) {
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        for (bool flush : {false, true}) {
          for (bool ieee : {false, true}) {
            const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                                   (uint64_t(rounding) << 24) |
                                   (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                                   (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                          : 0);
            for (bool p2 : {false, true}) {
              for (int rotation = 0; rotation < count; ++rotation) {
                uint32_t a[64], b[64], c[64], d[64];
                for (int lane = 0; lane < 64; ++lane) {
                  const Case &tc = cases[(rotation + lane * 5) % count];
                  a[lane] = tc.a;
                  b[lane] = tc.b;
                  c[lane] = tc.c;
                }
                const uint32_t *ap = a, *bp = b, *cp = c;
                uint32_t *dp = d;
                for (uint64_t mask : {UINT64_MAX, UINT64_C(0x8000000180018001)}) {
                  for (int wave : {32, 64}) {
                    std::fill_n(d, 64, 0xdeadbeefu);
                    const int status = wave == 32
                                           ? (p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1010
                                                 : rj_internal_arith_v_interp_p1_f32_w32_gfx1010)(
                                                 flags, uint32_t(mask), 0, dp, ap, bp, cp)
                                           : (p2 ? rj_internal_arith_v_interp_p2_f32_w64_gfx1010
                                                 : rj_internal_arith_v_interp_p1_f32_w64_gfx1010)(
                                                 flags, mask, 0, dp, ap, bp, cp);
                    ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
                    for (int lane = 0; lane < 64; ++lane) {
                      const uint32_t expected =
                          lane < wave && ((mask >> lane) & 1)
                              ? cases[(rotation + lane * 5) % count].expected[rounding]
                              : 0xdeadbeefu;
                      EXPECT_EQ(d[lane], expected) << cpu << '/' << rounding << '/' << lane;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
} // namespace

// Directed guest rounding remains observable even when Loose uses native arithmetic.
TEST(Gfx10Interpolation, LooseDirectedHalfOverflow) {
  for (auto cpu : test::supported_cpu_levels()) {
    uint32_t a[32]{0x3c00}, b[32]{std::bit_cast<uint32_t>(65520.f)}, c[32]{}, d[32]{};
    const uint32_t *ap = a, *bp = b, *cp = c;
    uint32_t *dp = d;
    d[0] = 0xdeadbeefU;
    ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w32_gfx10(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                                                              RJ_INTERNAL_ARITH_FP_ROUND_ZERO,
                                                          1, 0, dp, ap, bp, cp),
              RJ_INTERNAL_ARITH_SUCCESS);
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
  constexpr uint64_t kKeepIeee = RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  constexpr uint64_t kFlushIeee = RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  constexpr uint64_t kRtzKeepIeee =
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_ZERO;
  constexpr uint64_t kFlushNoIeee =
      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  constexpr std::array<Case, 16> cases{{
      // P1_F32 MODE[7:0] 0xf0: fused FMA differs from unfused gfx1010 (0x4080cd0c, 0x48adb9c8).
      {false, kKeepIeee, 0, 0x00800001u, 0x7f7fffffu, 0x3ccd0c7du, 0x4080cd0du},
      {false, kKeepIeee, 0, 0xdc6889f6u, 0xabbf40bdu, 0x3eaaaaabu, 0x48adb9c7u},
      {false, kKeepIeee, 0, 0x3e4a5c92u, 0x3ee14610u, 0x3e2cc8f6u, 0x3e82e92bu},
      // P1_F32 MODE[7:0] 0xf0 vs 0x00: denormal input & den*Inf preserved vs flushed.
      {false, kKeepIeee, 0, 0x00000001u, 0x4b8c5f5au, 0x00800001u, 0x014c5f5au},
      {false, kFlushIeee, 0, 0x00000001u, 0x4b8c5f5au, 0x00800001u, 0x00800001u},
      {false, kKeepIeee, 0, 0x00000001u, 0x7f800000u, 0x00800001u, 0x7f800000u},
      {false, kFlushIeee, 0, 0x00000001u, 0x7f800000u, 0x00800001u, 0xffc00000u},
      // P1_F32 MODE[7:0] 0xf3 (RTZ): fused tiny negative product subtracts 1 ULP from P0.
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x17585364u, 0x3f91a79bu, 0x3f91a79au},
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x7f7fffffu, 0x3f91a79bu, 0xd73d428eu},
      // P2_F32 MODE[7:0] 0xf0 & 0xf3: fused rounding, 0*Inf+NaN -> 0xffc00000, A > B > C NaN.
      {true, kKeepIeee, 0, 0x3ee4b54cu, 0x3eaf4e9bu, 0x3ccd0c7du, 0x3e363fb8u},
      {true, kRtzKeepIeee, 0, 0x3c1dd7a0u, 0x8d8840ceu, 0x00800001u, 0x8a2804f3u},
      {true, kKeepIeee, 0, 0x00000000u, 0x7f800000u, 0xffc00001u, 0xffc00000u},
      // interp-gfx10-probe/interp2.hip: test 9, iteration 18, lane 30,
      // full HW_REG_MODE=0x3f0 (IEEE=1, DX10_CLAMP=1); B sNaN wins over C qNaN.
      {true, kKeepIeee, 0, 0x3fdb88a4u, 0x7f800001u, 0xffc00001u, 0x7fc00001u},
      // RX 6800 XT silicon probes: IEEE=0 sNaN preservation, VOP3 OMOD/CLAMP/NEG_B/DX10_CLAMP.
      {false, kFlushNoIeee, 0, 0x7f800001u, 0x3f800000u, 0x3f800000u, 0x7f800001u},
      {false, kFlushNoIeee, RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP, 0x3e800000u,
       0x3f800000u, 0x3e800000u, 0x3f800000u},
      {false, kKeepIeee | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, RJ_INTERNAL_ARITH_ALU_CLAMP,
       0x3f800000u, 0x3f800000u, 0x7fc00001u, 0x7fc00001u},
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
        const auto call32 = tc.p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1030
                                  : rj_internal_arith_v_interp_p1_f32_w32_gfx1030;
        const auto call64 = tc.p2 ? rj_internal_arith_v_interp_p2_f32_w64_gfx1030
                                  : rj_internal_arith_v_interp_p1_f32_w64_gfx1030;
        ASSERT_EQ(call64(flags, mask64, tc.mode, dp, ap, bp, cp, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xcafebabeu);
          } else if ((lane % 5) == 0 || lane == 31 || lane == 63) {
            EXPECT_EQ(d[lane], tc.expected) << "lane=" << lane << " cpu=" << cpu;
          } else {
            // Lane 32 is active and ordinary: 1.25 * 0.5 + 2 = 2.625.
            ASSERT_EQ(lane, 32);
            EXPECT_EQ(d[lane], tc.mode & RJ_INTERNAL_ARITH_ALU_CLAMP ? 0x3f800000u : 0x40280000u);
          }
        }
        std::fill_n(d, 32, 0xdeadbeefu);
        ASSERT_EQ(call32(flags, uint32_t(mask64), tc.mode, dp, ap, bp, cp, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xdeadbeefu);
          } else if ((lane % 5) == 0 || lane == 31) {
            EXPECT_EQ(d[lane], tc.expected) << "w32 lane=" << lane << " cpu=" << cpu;
          }
        }
        // Active mode 3 requires status storage before touching D.
        std::fill_n(d, 64, 0x13579bdfu);
        EXPECT_EQ(
            call64(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | tc.fp_flags,
                   mask64, tc.mode, dp, ap, bp, cp, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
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
  for (uint64_t semantics :
       {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (uint64_t modifiers :
           {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
            uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_2)}) {
        std::fill_n(d, 32, 0xdeadbeefu);
        ASSERT_EQ(rj_internal_arith_v_interp_mov_f32_w32_gfx10(
                      cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0x80000001u,
                      modifiers, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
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
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                               RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        const uint64_t mode = RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP;
        ASSERT_EQ(rj_internal_arith_v_interp_mov_f32_w64_gfx10(flags, ~0ULL, mode, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], mov_words[lane & 3]);
        }
        EXPECT_EQ(rj_internal_arith_v_interp_mov_f32_w32_gfx10(
                      cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, ~0U, mode,
                      dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], mov_words[lane & 3]);
        }
      }

      // 2. V_INTERP_P1LL_F16 lo/hi and V_INTERP_P1LV_F16 with non-uniform lanes.
      {
        alignas(64) uint32_t a[64], b[64], c[64], d[64];
        // Provenance: hw-gfx1030.bin / hw-gfx1010.bin MODE[7:0] 0xf0 it=23 l=6 & it=39 l=2.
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
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                               RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16;
        ASSERT_EQ(rj_internal_arith_v_interp_p1ll_f16_w64_gfx10(flags, ~0ULL, 0, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x4044cbb0u : 0x3f06f663u);
        }
        ASSERT_EQ(rj_internal_arith_v_interp_p1ll_f16_w64_gfx10(
                      flags, ~0ULL, RJ_INTERNAL_ARITH_ALU_HIGH_A, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x7fc00000u : 0xffc02000u);
        }

        // V_INTERP_P1LV_F16 high with NEG_B | ABS_C (RX 6800 XT probe: 2*(-3) + |-1| = -5).
        std::fill_n(a, 64, 0x40003c00u);
        std::fill_n(b, 64, 0x40400000u);
        std::fill_n(c, 64, 0xbc004400u);
        ASSERT_EQ(rj_internal_arith_v_interp_p1lv_f16_w64_gfx10(flags, ~0ULL,
                                                                RJ_INTERNAL_ARITH_ALU_HIGH_A |
                                                                    RJ_INTERNAL_ARITH_ALU_NEG_B |
                                                                    RJ_INTERNAL_ARITH_ALU_ABS_C,
                                                                dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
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
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                               RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16;
        ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w64_gfx10(flags, ~0ULL, 0, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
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
        ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w32_gfx10(
                      flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, ~0U, 0, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x12340400u : 0x12340000u);
        }
        for (int lane = 0; lane < 32; ++lane) {
          b[lane] = (lane & 1) ? 0x387fe001u : 0x387fe000u;
          d[lane] = 0x12340000u;
        }
        ASSERT_EQ(
            rj_internal_arith_v_interp_p2_f16_w32_gfx10(
                flags | RJ_INTERNAL_ARITH_FP_ROUND_UP | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                ~0U, 0, dp, ap, bp, cp),
            RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], (lane & 1) ? 0x12340400u : 0x12340000u);
        }

        // FP16_OVFL saturates 65536.0 to 0x7bff and HIGH_D preserves the low half.
        std::fill_n(b, 32, 0x47800000u);
        std::fill_n(d, 32, 0x00005678u);
        ASSERT_EQ(rj_internal_arith_v_interp_p2_f16_w32_gfx10(flags | RJ_INTERNAL_ARITH_FP16_OVFL,
                                                              ~0U, RJ_INTERNAL_ARITH_ALU_HIGH_D, dp,
                                                              ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          EXPECT_EQ(d[lane], 0x7bff5678u);
        }
      }
    }
  }
}

// Hardware-captured vectors from AMD Radeon RX 5700 XT (gfx1010, hw-gfx1010.bin)
// covering unfused multiply-round-add with unconditional denormal flushing,
// specifically including lanes where gfx1010 != gfx1030 so a fused model fails.
TEST(Gfx10Interpolation, Rdna1UnfusedF32HardwareCaptures) {
  struct Case {
    bool p2;
    uint64_t fp_flags;
    uint64_t mode;
    uint32_t a, b, c, expected;
  };
  constexpr uint64_t kKeepIeee = RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  constexpr uint64_t kFlushIeee = RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                  RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  constexpr uint64_t kRtzKeepIeee =
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_ZERO;
  constexpr uint64_t kRtpKeepIeee = RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_UP;
  constexpr uint64_t kRtnKeepIeee =
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_DOWN;
  constexpr std::array<Case, 16> cases{{
      // P1_F32 MODE[7:0] 0xf0: unfused differs from fused gfx1030 (0x4080cd0d, 0x48adb9c7,
      // 0x3e82e92b).
      {false, kKeepIeee, 0, 0x00800001u, 0x7f7fffffu, 0x3ccd0c7du, 0x4080cd0cu},
      {false, kKeepIeee, 0, 0xdc6889f6u, 0xabbf40bdu, 0x3eaaaaabu, 0x48adb9c8u},
      {false, kKeepIeee, 0, 0x3e4a5c92u, 0x3ee14610u, 0x3e2cc8f6u, 0x3e82e92au},
      // P1_F32 MODE[7:0] 0xf0: denormal inputs and den*Inf are still flushed despite MODE keeping
      // denorms.
      {false, kKeepIeee, 0, 0x00000001u, 0x4b8c5f5au, 0x00800001u, 0x00800001u},
      {false, kKeepIeee, 0, 0x00000001u, 0x7f800000u, 0x00800001u, 0xffc00000u},
      // P1_F32 MODE[7:0] 0xf3 (RTZ): unfused tiny product flushes before add (gfx1030 gives
      // 0x3f91a79a).
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x17585364u, 0x3f91a79bu, 0x3f91a79bu},
      {false, kRtzKeepIeee, 0, 0x973d428fu, 0x7f7fffffu, 0x3f91a79bu, 0xd73d428du},
      // P2_F32 MODE[7:0] 0xf0 & 0xf3: unfused differs from fused gfx1030 (0x3e363fb8, 0x8a2804f3).
      {true, kKeepIeee, 0, 0x3ee4b54cu, 0x3eaf4e9bu, 0x3ccd0c7du, 0x3e363fb9u},
      {true, kRtzKeepIeee, 0, 0x3c1dd7a0u, 0x8d8840ceu, 0x00800001u, 0x8a2804f2u},
      // P2_F32 MODE[7:0] 0xf0: den*Inf+qNaN flushes den->0 first so 0*Inf beats qNaN (gfx1030:
      // 0x7fc00000).
      {true, kKeepIeee, 0, 0x00000001u, 0x7f800000u, 0x7fc00000u, 0xffc00000u},
      // Legacy capture FP fields 0xf0: 0*Inf+qNaN -> 0xffc00000.
      {true, kKeepIeee, 0, 0x00000000u, 0x7f800000u, 0xffc00001u, 0xffc00000u},
      // interp-gfx10-probe/interp2.hip: test 9, iteration 18, lane 30,
      // full HW_REG_MODE=0x3f0 (IEEE=1, DX10_CLAMP=1); B sNaN wins over C qNaN.
      {true, kKeepIeee, 0, 0x3fdb88a4u, 0x7f800001u, 0xffc00001u, 0x7fc00001u},
      // interp-gfx10-probe/interp2.hip: test 0, iteration 0, lane 2,
      // full HW_REG_MODE=0x1f0 (IEEE=0, DX10_CLAMP=1) preserves the signaling payload.
      {false, 0, 0, 0x3f800000u, 0x7f800001u, 0x3f460e00u, 0x7f800001u},
      // Exact cancellation plus the product boundary corrected by 2026-12-03 probe4B.
      {false, kRtnKeepIeee, 0, 0x3f800000u, 0x3f800000u, 0xbf800000u, 0x80000000u},
      {false, kRtpKeepIeee, 0, 0x00800000u, 0x3f7fffffu, 0x00000000u, 0x00000000u},
      {false, kFlushIeee, RJ_INTERNAL_ARITH_ALU_NEG_B, 0x00800001u, 0xff7fffffu, 0x3ccd0c7du,
       0x4080cd0cu},
  }};

  for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
    for (uint64_t cpu : test::supported_cpu_levels()) {
      for (const auto &tc : cases) {
        alignas(64) uint32_t a[64], b[64], c[64], d[64];
        for (int lane = 0; lane < 64; ++lane) {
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
        const auto call32 = tc.p2 ? rj_internal_arith_v_interp_p2_f32_w32_gfx1010
                                  : rj_internal_arith_v_interp_p1_f32_w32_gfx1010;
        const auto call64 = tc.p2 ? rj_internal_arith_v_interp_p2_f32_w64_gfx1010
                                  : rj_internal_arith_v_interp_p1_f32_w64_gfx1010;
        ASSERT_EQ(call64(flags, mask64, tc.mode, dp, ap, bp, cp), RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xcafebabeu);
          } else if ((lane % 5) == 0 || lane == 31 || lane == 63) {
            EXPECT_EQ(d[lane], tc.expected) << "lane=" << lane << " cpu=" << cpu;
          }
        }
        std::fill_n(d, 32, 0xdeadbeefu);
        ASSERT_EQ(call32(flags, uint32_t(mask64), tc.mode, dp, ap, bp, cp),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 32; ++lane) {
          if (!((mask64 >> lane) & 1ULL)) {
            EXPECT_EQ(d[lane], 0xdeadbeefu);
          } else if ((lane % 5) == 0 || lane == 31) {
            EXPECT_EQ(d[lane], tc.expected) << "w32 lane=" << lane << " cpu=" << cpu;
          }
        }
      }
    }
  }
}
