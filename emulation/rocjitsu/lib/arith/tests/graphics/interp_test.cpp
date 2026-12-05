// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP16/FP32 interpolation stages and quad-lane operand routing.

#include "graphics/helpers.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_graphics.h"

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p10_f32_w32, 0,
                                            rocjitsu::arith::test::GraphicsFamily::Interp32, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p2_f32_w32, 1,
                                            rocjitsu::arith::test::GraphicsFamily::Interp32, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10F16F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p10_f16_f32_w32, 0,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2F16F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p2_f16_f32_w32, 1,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10RtzF16F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p10_rtz_f16_f32_w32, 2,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2RtzF16F32W32, Arithmetic) {
  rocjitsu::arith::test::check_graphics<32>(rj_arith_v_interp_p2_rtz_f16_f32_w32, 3,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p10_f32_w64, 0,
                                            rocjitsu::arith::test::GraphicsFamily::Interp32, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p2_f32_w64, 1,
                                            rocjitsu::arith::test::GraphicsFamily::Interp32, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10F16F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p10_f16_f32_w64, 0,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2F16F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p2_f16_f32_w64, 1,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP10RtzF16F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p10_rtz_f16_f32_w64, 2,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

// Check graphics results, modifiers, EXEC masks, and source/destination aliases.
TEST(GraphicsInterpP2RtzF16F32W64, Arithmetic) {
  rocjitsu::arith::test::check_graphics<64>(rj_arith_v_interp_p2_rtz_f16_f32_w64, 3,
                                            rocjitsu::arith::test::GraphicsFamily::Interp16, false);
}

namespace {

// Hardware results at MODE 0xf0 (denormals kept, nearest even), where no round/denormal flag
// selects the guest path. Operands are the ones lane 0 reads: A[1] (P10) or A[2] (P2), B[0] and
// C[0]. An invalid product returns 0xffc00000 even when C is a NaN; otherwise the first NaN of
// A, B, C is returned after NEG, and an FP16 NaN keeps its payload when widened. gfx1201 and
// gfx1100 with MODE.IEEE set quiet that NaN; gfx1100 with IEEE clear returns it unquieted.
struct NanCase {
  int op;
  bool ieee;
  uint32_t modifiers, a, b, c, expected;
};

const NanCase nan_cases[] = {
    {0, true, 0, 0x7f800000, 0, 0x7fc00000, 0xffc00000},
    {0, true, 0, 0x7f800000, 0, 0x7f800001, 0xffc00000},
    {0, true, RJ_ARITH_ALU_NEG_A, 0x7fc00000, 0x7fc00000, 0, 0xffc00000},
    {0, true, RJ_ARITH_ALU_NEG_B, 0x7fc00000, 0x7fc00000, 0, 0x7fc00000},
    {1, true, 0, 0x7f800001, 0x7fc00000, 0, 0x7fc00001},
    {1, true, RJ_ARITH_ALU_NEG_A, 0x7f800001, 0x7fc00000, 0, 0xffc00001},
    {1, true, RJ_ARITH_ALU_NEG_C, 0xff800000, 0, 0x7f800001, 0xffc00000},
    {2, true, 0, 0x83ff7c00, 0, 0xb8007c01, 0xffc00000},
    {2, true, RJ_ARITH_ALU_HIGH_A, 0x7e553e00, 0x7fc00000, 0x80000000, 0x7fcaa000},
    {3, true, RJ_ARITH_ALU_HIGH_A, 0x7e553e00, 0x7fc00000, 0x80000000, 0x7fcaa000},
    {3, true, RJ_ARITH_ALU_NEG_C, 0xcae0fde7, 0x7faac328, 0x82a84d0c, 0xfffce000},
    {0, false, RJ_ARITH_ALU_NEG_A, 0x7f88174e, 0x80ee2802, 0x43900000, 0xff88174e},
    {1, false, RJ_ARITH_ALU_NEG_A, 0x7fab7504, 0x42900000, 0x45e510ef, 0xffab7504},
    {2, false, RJ_ARITH_ALU_NEG_C, 0xbc008000, 0, 0xb8007c01, 0xff802000},
};

} // namespace

// Check NaN results against the hardware without round/denormal controls, in Compatibility and
// every bit-exact semantics, so a dispatch change in any policy shows up as a wrong NaN.
TEST(GraphicsInterpW32, ExactNanMatchesHardware) {
  decltype(&rj_arith_v_interp_p10_f32_w32) calls[] = {
      rj_arith_v_interp_p10_f32_w32, rj_arith_v_interp_p2_f32_w32,
      rj_arith_v_interp_p10_f16_f32_w32, rj_arith_v_interp_p10_rtz_f16_f32_w32};
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_ARITH_SEMANTICS_COMPATIBILITY, RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT,
          RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (const NanCase &test : nan_cases) {
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << (&test - nan_cases));
        const bool p2 = test.op == 1;
        rocjitsu::arith::test::Registers<4, 32> r{};
        r.v[0][p2 ? 2 : 1] = test.a;
        r.v[1][0] = test.b;
        r.v[2][0] = test.c;
        const uint64_t flags = cpu | semantics | (test.ieee ? RJ_ARITH_FP_IEEE_MODE : 0);
        ASSERT_EQ(calls[test.op](flags, 1, test.modifiers, r.v + 3, r.v, r.v + 1, r.v + 2),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(r.v[3][0], test.expected);
      }
    }
  }
}

namespace {

// Operands spanning the ranges that separate the specialized kernels from the guest model:
// normals, both zeroes, the denormal boundary, infinities, and quiet and signaling NaNs.
const uint32_t dispatch_pool[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x40490fdb, 0x7f7fffff, 0xff7fffff,
    0x00800000, 0x80800000, 0x00000001, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc00000,
    0x7f800001, 0xffc00000, 0x33000000, 0x4b000000, 0x3f7fffff, 0x5f000000,
};

} // namespace

// Compare quad routing and numerical results with the inherited guest model.
// Compatibility/bit-exact modes also require identical NaN payloads; Loose permits
// native NaN handling and rounding. All CPU levels exercise their selected backend.
TEST(GraphicsInterpW32, MatchesTheGuestModelWithoutGuestControls) {
  constexpr int pool = sizeof(dispatch_pool) / sizeof(dispatch_pool[0]);
  const uint32_t modifiers[] = {0, RJ_ARITH_ALU_NEG_A, RJ_ARITH_ALU_NEG_B, RJ_ARITH_ALU_NEG_C,
                                RJ_ARITH_ALU_CLAMP};
  // P10 and P2 read different quad lanes for A and C, and the FP16 form widens A and C.
  struct Form {
    const char *name;
    decltype(&rj_arith_v_interp_p10_f32_w32) call;
    bool p2, half;
  };
  const Form forms[] = {
      {"p10_f32", rj_arith_v_interp_p10_f32_w32, false, false},
      {"p2_f32", rj_arith_v_interp_p2_f32_w32, true, false},
      {"p10_f16", rj_arith_v_interp_p10_f16_f32_w32, false, true},
  };
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool ieee : {false, true}) {
      for (uint32_t modifier : modifiers) {
        for (const Form &form : forms) {
          for (int seed = 0; seed < pool; ++seed) {
            SCOPED_TRACE(::testing::Message() << cpu << '/' << ieee << '/' << modifier << '/'
                                              << form.name << '/' << seed);
            // Unmodified P2 selects AVX-512 only with an aligned streaming source.
            // B/C retain their guarded, unaligned views below.
            alignas(64) uint32_t a[32];
            uint32_t b[32], c[32];
            // Walk the pool across lanes so each quad mixes finite and non-finite operands.
            for (int lane = 0; lane < 32; ++lane) {
              a[lane] = dispatch_pool[(seed + lane) % pool];
              b[lane] = dispatch_pool[(seed + lane * 3 + 1) % pool];
              c[lane] = dispatch_pool[(seed + lane * 7 + 2) % pool];
            }

            // The guest model: broadcast the quad coefficients, then one exact mixed FMA.
            uint32_t av[32], cv[32], expected[32];
            for (int lane = 0; lane < 32; ++lane) {
              av[lane] = a[(lane & ~3) + (form.p2 ? 2 : 1)];
              cv[lane] = c[form.p2 ? lane : (lane & ~3)];
              expected[lane] = 0xdeadbe00u + uint32_t(lane);
            }
            uint32_t *ep = expected;
            const uint32_t *avp = av, *bp = b, *cvp = cv;
            const uint64_t guest_flags =
                cpu | (ieee ? RJ_ARITH_FP_IEEE_MODE : 0) | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
            const uint64_t guest_mode =
                modifier | (form.half ? RJ_ARITH_MIX_F16_A | RJ_ARITH_MIX_F16_C : 0);
            ASSERT_EQ(rj_arith_v_fma_mix_f32_w32(guest_flags, ~0u, guest_mode, &ep, &avp, &bp, &cvp,
                                                 nullptr),
                      RJ_ARITH_SUCCESS);

            for (uint64_t semantics :
                 {RJ_ARITH_SEMANTICS_LOOSE, RJ_ARITH_SEMANTICS_COMPATIBILITY,
                  RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
              rocjitsu::arith::test::Registers<4, 32> r{};
              for (int lane = 0; lane < 32; ++lane) {
                r.v[1][lane] = b[lane];
                r.v[2][lane] = c[lane];
                r.v[3][lane] = 0xdeadbe00u + uint32_t(lane);
              }
              const uint64_t flags = cpu | semantics | (ieee ? RJ_ARITH_FP_IEEE_MODE : 0);
              const uint32_t *source_a = a;
              ASSERT_EQ(form.call(flags, ~0u, modifier, r.v + 3, &source_a, r.v + 1, r.v + 2),
                        RJ_ARITH_SUCCESS)
                  << semantics;
              for (int lane = 0; lane < 32; ++lane) {
                if (semantics == RJ_ARITH_SEMANTICS_LOOSE) {
                  rocjitsu::arith::test::expect_f32(r.v[3][lane],
                                                    std::bit_cast<float>(expected[lane]), semantics,
                                                    /*atol=*/1e-44f, /*rtol=*/2e-7f);
                } else {
                  EXPECT_EQ(r.v[3][lane], expected[lane]) << semantics << " lane " << lane;
                }
              }
            }
          }
        }
      }
    }
  }
}

// Alias the broadcast source and place exceptional inputs in the second SIMD block.
// A whole-wave fallback must still see the original first block.
TEST(GraphicsInterpW32, DenormalControlsMatchMixedFmaWithAliasedSource) {
  using namespace rocjitsu::arith::test;
  struct Inputs {
    uint32_t x, y, z;
  };
  constexpr Inputs inputs[] = {
      {0x40490fdb, 0x3f7fffff, 0xbf800000}, // Ordinary nearest-even FMA
      {0x80000000, 0x3f800000, 0x80000000}, // Matching negative zeros
      {0x7f7fffff, 0x40000000, 0},          // Finite overflow
      {0x00800000, 0x3f7fffff, 0},          // Tiny product rounding to the minimum normal
      {0x80800000, 0x3f000000, 0},          // Negative subnormal output
      {0x80000001, 0x7f7fffff, 0},          // Subnormal input
      {0x7f800001, 0x3f800000, 0},          // Signaling NaN
      {0x7f800000, 0, 0xffc00001},          // Invalid product
  };
  constexpr uint32_t exec = 0x29a57fbd;
  for (auto cpu : supported_cpu_levels()) {
    for (const uint64_t flush :
         {RJ_ARITH_FP_FLUSH_INPUT_DENORMALS, RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
          RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS}) {
      const uint64_t flags = cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | flush;
      for (bool p2 : {false, true}) {
        auto call = p2 ? rj_arith_v_interp_p2_f32_w32 : rj_arith_v_interp_p10_f32_w32;
        for (auto input : inputs) {
          SCOPED_TRACE(::testing::Message() << flags << '/' << p2 << '/' << input.x);
          Registers<6, 32> r{};
          for (int lane = 0; lane < 32; ++lane) {
            const auto v = lane < 16 ? inputs[0] : input;
            r.v[0][lane] = (lane & 3) == (p2 ? 2 : 1) ? v.x : 0x3e800000;
            r.v[1][lane] = v.y;
            r.v[2][lane] = p2 || !(lane & 3) ? v.z : 0x3f000000;
            r.v[3][lane] = v.x;
            r.v[4][lane] = v.z;
            r.v[5][lane] = r.v[0][lane];
          }
          ASSERT_EQ(rj_arith_v_fma_mix_f32_w32(flags, exec, 0, r.v + 5, r.v + 3, r.v + 1, r.v + 4,
                                               nullptr),
                    RJ_ARITH_SUCCESS);
          ASSERT_EQ(call(flags, exec, 0, r.v, r.v, r.v + 1, r.v + 2), RJ_ARITH_SUCCESS);
          for (int lane = 0; lane < 32; ++lane) {
            EXPECT_EQ(r.v[0][lane], r.v[5][lane]) << lane;
          }
        }
      }
    }
  }
}

// Distinguish finite overflow from infinity inputs, including the other packed half.
TEST(GraphicsInterpW32, LooseFiniteOverflowAndGuestControls) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (bool infinity : {false, true}) {
      for (bool saturate : {false, true}) {
        for (bool rtz : {false, true}) {
          Registers<4, 32> r{};
          for (int lane = 0; lane < 32; ++lane) {
            r.v[0][lane] = 0x4000U;
            r.v[1][lane] = (infinity ? 0x7f800000U : 0x7f7fffffU) | (lane == 1 ? 0x80000000U : 0);
            r.v[2][lane] = 0;
            r.v[3][lane] = 0xdeadbeefU;
          }
          auto call = rtz ? rj_arith_v_interp_p2_rtz_f16_f32_w32 : rj_arith_v_interp_p2_f16_f32_w32;
          ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_LOOSE | (saturate ? RJ_ARITH_FP16_OVFL : 0), 3, 0,
                         r.v + 3, r.v, r.v + 1, r.v + 2),
                    RJ_ARITH_SUCCESS);
          const uint32_t half = !infinity && (rtz || saturate) ? 0x7bffU : 0x7c00U;
          EXPECT_EQ(r.v[3][0], 0xdead0000U | half);
          EXPECT_EQ(r.v[3][1], 0xdead8000U | half);
          EXPECT_EQ(r.v[3][2], 0xdeadbeefU);
        }
      }
    }
    Registers<4, 32> r{};
    for (int lane = 0; lane < 32; ++lane) {
      r.v[0][lane] = 0x3c00U;
      r.v[1][lane] = 0x477ff000U; // 65520: halfway beyond the largest finite half.
      r.v[2][lane] = 0;
      r.v[3][lane] = 0xdeadbeefU;
    }
    ASSERT_EQ(rj_arith_v_interp_p2_rtz_f16_f32_w32(cpu | RJ_ARITH_SEMANTICS_LOOSE |
                                                       RJ_ARITH_FP_FLUSH_INPUT_DENORMALS,
                                                   1, 0, r.v + 3, r.v, r.v + 1, r.v + 2),
              RJ_ARITH_SUCCESS);
    EXPECT_EQ(r.v[3][0], 0xdead7bffU);
    EXPECT_EQ(r.v[3][1], 0xdeadbeefU);
    for (int lane = 0; lane < 32; ++lane) {
      r.v[0][lane] = r.v[1][lane] = 0x3f800000U;
      r.v[2][lane] = 0x33800000U; // 2^-24: a halfway FP32 addition.
    }
    ASSERT_EQ(rj_arith_v_interp_p2_f32_w32(cpu | RJ_ARITH_SEMANTICS_LOOSE | RJ_ARITH_FP_ROUND_UP, 1,
                                           0, r.v + 3, r.v, r.v + 1, r.v + 2),
              RJ_ARITH_SUCCESS);
    EXPECT_EQ(r.v[3][0], 0x3f800001U);
    EXPECT_EQ(r.v[3][1], 0xdeadbeefU);
  }
}
