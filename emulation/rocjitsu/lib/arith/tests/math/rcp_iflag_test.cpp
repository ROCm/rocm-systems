// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for reciprocal-with-flags numeric results and FP-status behavior.

#include "math/unary_test.h"
#include "rj_arith/detail/rj_arith_math.h"
#include <algorithm>

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpIflagF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_rcp_iflag_f32_w32, 5,
                                                       true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpIflagF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_rcp_iflag_f32_w32_gfx12,
                                                      5, true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpIflagF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_rcp_iflag_f32_w64, 5,
                                                       true);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpIflagF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_rcp_iflag_f32_w64_gfx12,
                                                      5, true);
}

// gfx1100 IEEE=0 capture (hw1100-noieee): RCP_IFLAG OMOD applies under every captured MODE,
// including kept F32 output denormals (0xf0, 0xa0, 0xff), with identical results.
TEST(MathRcpIflagF32Gfx11, CapturedOmodWithIeeeClear) {
  using namespace rocjitsu::arith::test;
  const uint32_t inputs[] = {0x00800000, 0x3f800000, 0xff800000, 0x3fc00000};
  const struct {
    uint64_t omod;
    uint32_t expected[4];
  } cases[] = {{RJ_INTERNAL_ARITH_ALU_OMOD_2, {0x7f000000, 0x40000000, 0, 0x3faaaaaa}},
               {RJ_INTERNAL_ARITH_ALU_OMOD_4, {0x7f800000, 0x40800000, 0, 0x402aaaaa}},
               {RJ_INTERNAL_ARITH_ALU_OMOD_HALF, {0x7e000000, 0x3f000000, 0, 0x3eaaaaaa}}};
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (uint32_t m : {0xf0u, 0x00u, 0xffu, 0x50u, 0xa0u}) {
        for (const auto &sample : cases) {
          for (bool wide : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << cpu << '/' << RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT << '/'
                         << std::hex << m << '/' << sample.omod << '/' << wide);
            uint32_t a[64], d[64], status = 0;
            for (int lane = 0; lane < 64; ++lane) {
              a[lane] = inputs[lane % 4];
            }
            uint32_t *dest[] = {d};
            const uint32_t *source[] = {a};
            // Translate the F32 denormal fields (the entry point takes no rounding control);
            // the capture leaves DX10_CLAMP and IEEE clear.
            const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                                   RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                                   (m & 0x10 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                                   (m & 0x20 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
            ASSERT_EQ(wide ? rj_internal_arith_v_rcp_iflag_f32_w64(flags, ~0ULL, sample.omod, dest,
                                                                   source, &status)
                           : rj_internal_arith_v_rcp_iflag_f32_w32(flags, ~0U, sample.omod, dest,
                                                                   source, &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < (wide ? 64 : 32); ++lane) {
              EXPECT_EQ(d[lane], sample.expected[lane % 4]) << lane;
            }
          }
        }
      }
    }
  }
}

// gfx1100 IEEE=1 capture (hw2-gfx1100): IEEE mode disables RCP_IFLAG OMOD under every captured
// MODE, so mul:2, mul:4 and div:2 all return the unscaled reciprocal (1.0 mul:2 -> 1.0).
TEST(MathRcpIflagF32Gfx11, CapturedOmodIgnoredWithIeeeSet) {
  using namespace rocjitsu::arith::test;
  const uint32_t inputs[] = {0x00800000, 0x3f800000, 0xff800000, 0x3fc00000};
  const uint32_t expected[] = {0x7e800000, 0x3f800000, 0x80000000, 0x3f2aaaaa};
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (uint32_t m : {0xf0u, 0x00u, 0xffu, 0x50u, 0xa0u}) {
        for (uint64_t omod :
             {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4),
              uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
          for (bool wide : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << cpu << '/' << RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT << '/'
                         << std::hex << m << '/' << omod << '/' << wide);
            uint32_t a[64], d[64], status = 0;
            for (int lane = 0; lane < 64; ++lane) {
              a[lane] = inputs[lane % 4];
            }
            uint32_t *dest[] = {d};
            const uint32_t *source[] = {a};
            const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                                   RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                                   (m & 0x10 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                                   (m & 0x20 ? 0 : RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
            ASSERT_EQ(wide ? rj_internal_arith_v_rcp_iflag_f32_w64(flags, ~0ULL, omod, dest, source,
                                                                   &status)
                           : rj_internal_arith_v_rcp_iflag_f32_w32(flags, ~0U, omod, dest, source,
                                                                   &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < (wide ? 64 : 32); ++lane) {
              EXPECT_EQ(d[lane], expected[lane % 4]) << lane;
            }
          }
        }
      }
    }
  }
}

TEST(MathRcpIflagF32Gfx11, EncodedOmodAndDppRowMaskSuppressIflag) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    uint32_t input[32] = {0x80000001u}, output[32] = {0xdeadbeefu};
    const uint32_t *source = input;
    uint32_t *dest = output;
    uint32_t state = 0x80000001u;
    const uint64_t flags =
        cpu | semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
    // Zero row mask hides all destination writes. Quad-perm zero routes lane zero to itself.
    const uint64_t dpp = RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
    ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32(flags, 1, dpp, &dest, &source, &state),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(state, 0x80000001u);
    EXPECT_EQ(output[0], 0xdeadbeefu);
    ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32(flags, 1, dpp | RJ_INTERNAL_ARITH_DPP_ROW_MASK,
                                                    &dest, &source, &state),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(state, 0x80000041u);
    state = 0x80000001u;
    ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32(flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_2, &dest,
                                                    &source, &state),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(state, 0x80000001u);
    EXPECT_EQ(output[0], 0xff800000u);
    ASSERT_EQ(rj_internal_arith_v_rcp_iflag_f32_w32(flags & ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1,
                                                    0, &dest, &source, &state),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(state, 0x80000001u);
  }
}

TEST(MathRcpIflagF32, Dpp16UsesOriginalExecAndQualifyingDestinations) {
  const auto check = [](auto call, unsigned width, bool gfx12) {
    // ROW_SHR1 routes lane 3, outside destination bank 1, to lane 4.
    const uint64_t route = RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_ROW_MASK |
                           (2ull << RJ_INTERNAL_ARITH_DPP_BANK_SHIFT) |
                           (0x111ull << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT);
    const unsigned src = width - 13, dst = src + 1;
    for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      for (bool active : {false, true}) {
        for (bool fi : {false, true}) {
          for (bool bc : {false, true}) {
            uint32_t regs[64]{}, state = 0x10;
            regs[src] = 0x40000000u;
            const uint32_t *a = regs;
            uint32_t *d = regs;
            const uint64_t flags =
                cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
            const uint64_t exec = (1ull << dst) | (active ? 1ull << src : 0);
            const uint64_t modifiers = route | (fi ? RJ_INTERNAL_ARITH_DPP_FI : 0) |
                                       (bc ? RJ_INTERNAL_ARITH_DPP_BOUND_CTRL : 0);
            ASSERT_EQ(call(flags | (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF), exec,
                           modifiers, &d, &a, &state),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(regs[src], 0x40000000u);
            EXPECT_EQ(regs[dst], active || fi ? 0x3f000000u : bc ? 0x7f800000u : 0u);
            EXPECT_EQ(state, !active && !fi && bc ? 0x50u : 0x10u);
          }
        }
      }
    }
  };
  check(rj_internal_arith_v_rcp_iflag_f32_w32_gfx10, 32, false);
  check(rj_internal_arith_v_rcp_iflag_f32_w64_gfx10, 64, false);
  check(rj_internal_arith_v_rcp_iflag_f32_w32, 32, false);
  check(rj_internal_arith_v_rcp_iflag_f32_w64, 64, false);
  check(rj_internal_arith_v_rcp_iflag_f32_w32_gfx12, 32, true);
  check(rj_internal_arith_v_rcp_iflag_f32_w64_gfx12, 64, true);
}

// Preserved output denormals (guest MODE=0xf0) make the gfx942 model drop OMOD. Only Loose keeps
// that fallback; BestEffort returns the RDNA result for 2.0 mul:2 and leaves status untouched.
TEST(MathRcpIflagF32Gfx10, BestEffortUsesRdnaModel) {
  const struct {
    uint64_t semantics;
    uint32_t expected;
  } cases[] = {{RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 0x3f000000u},
               {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, 0x3f800000u}};
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &c : cases) {
      for (bool wide : {false, true}) {
        SCOPED_TRACE(::testing::Message() << cpu << '/' << c.semantics << '/' << wide);
        uint32_t a[64], d[64], status = 0x80u;
        std::fill_n(a, 64, 0x40000000u);
        std::fill_n(d, 64, 0xdeadbeefu);
        uint32_t *dest[] = {d};
        const uint32_t *source[] = {a};
        const uint64_t flags = cpu | c.semantics | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
        ASSERT_EQ(wide ? rj_internal_arith_v_rcp_iflag_f32_w64_gfx10(
                             flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_2, dest, source, &status)
                       : rj_internal_arith_v_rcp_iflag_f32_w32_gfx10(
                             flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_2, dest, source, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(d[0], c.expected);
        EXPECT_EQ(d[1], 0xdeadbeefu);
        EXPECT_EQ(status, 0x80u);
      }
    }
  }
}
