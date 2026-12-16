// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP16/BF16 DOT2 arithmetic, modifiers, and exact reference cases.

#include "common/cpu.h"
#include "common/dpp_reference.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "dot/dot2_cases.h"
#include "dot/helpers.h"
#include "rj_arith/detail/rj_arith_dot.h"
#include "rj_cpu/rj_cpu.h"
#include <bit>

#include <algorithm>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

static const uint32_t dot2_modifiers =
    RJ_INTERNAL_ARITH_DOT_NEG_LO_A | RJ_INTERNAL_ARITH_DOT_NEG_LO_B | RJ_INTERNAL_ARITH_DOT_NEG_C |
    RJ_INTERNAL_ARITH_DOT_NEG_HI_A | RJ_INTERNAL_ARITH_DOT_NEG_HI_B |
    RJ_INTERNAL_ARITH_DOT_LO_A_HIGH | RJ_INTERNAL_ARITH_DOT_LO_B_HIGH |
    RJ_INTERNAL_ARITH_DOT_HI_A_LOW | RJ_INTERNAL_ARITH_DOT_HI_B_LOW | RJ_INTERNAL_ARITH_DOT_CLAMP |
    RJ_INTERNAL_ARITH_DOT_ABS_C;

// Undo A sign modifiers so stored DOT2 cases exercise the requested instruction flags.
uint32_t undo_dot2_a(uint32_t a, uint32_t instruction_flags) {
  a ^= (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_A ? 0x8000U : 0) |
       (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_A ? 0x80000000U : 0);
  if ((instruction_flags & (RJ_INTERNAL_ARITH_DOT_LO_A_HIGH | RJ_INTERNAL_ARITH_DOT_HI_A_LOW)) ==
      (RJ_INTERNAL_ARITH_DOT_LO_A_HIGH | RJ_INTERNAL_ARITH_DOT_HI_A_LOW)) {
    a = (a << 16) | (a >> 16);
  }
  return a;
}

// Undo B sign modifiers so stored DOT2 cases exercise the requested instruction flags.
uint32_t undo_dot2_b(uint32_t b, uint32_t instruction_flags) {
  b ^= (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_LO_B ? 0x8000U : 0) |
       (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_HI_B ? 0x80000000U : 0);
  if ((instruction_flags & (RJ_INTERNAL_ARITH_DOT_LO_B_HIGH | RJ_INTERNAL_ARITH_DOT_HI_B_LOW)) ==
      (RJ_INTERNAL_ARITH_DOT_LO_B_HIGH | RJ_INTERNAL_ARITH_DOT_HI_B_LOW)) {
    b = (b << 16) | (b >> 16);
  }
  return b;
}

// Check stored exact DOT2 cases across CPU levels and modifier encodings for the supplied entry
// point. Every supported mode, including mode 3, must leave the seeded status word unchanged.
template <int Lanes, bool Accumulate, bool Gfx12, typename Call>
void check_exact_dot2_preserving_status(Call call, const Dot2Case (&cases)[16]) {
  using Mask = WaveMask<Lanes>;
  const uint32_t modifiers[] = {0,
                                RJ_INTERNAL_ARITH_DOT_NEG_LO_A,
                                RJ_INTERNAL_ARITH_DOT_NEG_HI_B,
                                RJ_INTERNAL_ARITH_DOT_NEG_C,
                                dot2_modifiers & ~RJ_INTERNAL_ARITH_DOT_ABS_C,
                                RJ_INTERNAL_ARITH_DOT_CLAMP,
                                RJ_INTERNAL_ARITH_DOT_LO_A_HIGH,
                                RJ_INTERNAL_ARITH_DOT_LO_B_HIGH,
                                RJ_INTERNAL_ARITH_DOT_HI_A_LOW,
                                RJ_INTERNAL_ARITH_DOT_HI_B_LOW};
  // Both routings are in-range permutations with FI enabled, so every active
  // lane receives a captured A. Choose its matching B/C in the destination lane.
  const uint64_t routes[] = {0, dpp_modes[1],
                             RJ_INTERNAL_ARITH_DPP16 | RJ_INTERNAL_ARITH_DPP_FI |
                                 (0x1bULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                                 RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK};
  auto cpu_levels = supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : semantics_modes()) {
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
        continue;
      }
      for (int scenario = 0; scenario < 15; ++scenario) {
        uint32_t modifier = Accumulate ? 0 : scenario < 5 ? 0 : modifiers[scenario - 5];
        bool same_halves = !Accumulate && scenario >= 11;
        uint64_t instruction_flags = modifier | routes[scenario % 3];
        Mask exec_mask = exec_mask_for_case<Lanes>(scenario < 5 ? scenario : scenario % 2 ? 0 : 3);
        Registers<4, Lanes> input;
        uint32_t expected[Lanes];
        for (int lane = 0; lane < Lanes; ++lane) {
          input.v[0][lane] = undo_dot2_a(cases[same_halves ? 2 : lane % 16].a, modifier);
        }
        for (int lane = 0; lane < Lanes; ++lane) {
          int source = lane;
          if (instruction_flags & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)) {
            ASSERT_TRUE(dpp_source(instruction_flags, ~Mask(0), lane, source));
            ASSERT_GE(source, 0);
          }
          auto f = cases[same_halves ? 2 : source % 16];
          input.v[1][lane] = undo_dot2_b(f.b, modifier);
          input.v[2][lane] = f.c ^ (modifier & RJ_INTERNAL_ARITH_DOT_NEG_C ? 0x80000000U : 0);
          input.v[3][lane] = Accumulate ? input.v[2][lane] : 0xdeadbeefU;
          expected[lane] = f.expected;
        }
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << scenario);
        for (int aliasing_offset : {3, 0, 1, 2}) {
          auto r = input;
          uint32_t want[Lanes];
          for (int lane = 0; lane < Lanes; ++lane) {
            want[lane] = expected[lane];
          }
          uint64_t flags = cpu | semantics | (scenario % 2 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0);
          if constexpr (Accumulate) {
            if (aliasing_offset < 2) {
              // Aliasing old D with A/B changes the accumulator. A disjoint
              // execution checks snapshot semantics only; numerical correctness
              // is independently checked against the captures for D=C/disjoint.
              auto separate = input;
              for (int lane = 0; lane < Lanes; ++lane) {
                separate.v[3][lane] = input.v[aliasing_offset][lane];
              }
              uint32_t status = 0x80000055U;
              ASSERT_EQ(
                  (invoke_dot<true, true>(call, flags, exec_mask, instruction_flags, separate.v + 3,
                                          separate.v, separate.v + 1, separate.v + 2, &status)),
                  RJ_INTERNAL_ARITH_SUCCESS);
              for (int lane = 0; lane < Lanes; ++lane) {
                want[lane] = separate.v[3][lane];
              }
            }
          }
          uint32_t status = scenario % 2 ? 0xffffff80U : 0x80000055U, old_status = status;
          uint32_t *status_ptr =
              semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
                      scenario % 2
                  ? &status
                  : nullptr;
          ASSERT_EQ((invoke_dot<Accumulate, true>(
                        call, flags, exec_mask, instruction_flags,
                        exec_mask ? r.v + aliasing_offset : nullptr, exec_mask ? r.v : nullptr,
                        exec_mask ? r.v + 1 : nullptr, exec_mask ? r.v + 2 : nullptr, status_ptr)),
                    RJ_INTERNAL_ARITH_SUCCESS);
          // Status-preserving contract: no semantics mode may set or clear a bit.
          EXPECT_EQ(status, old_status);
          r.expect_preserved(input, aliasing_offset, 1);
          for (int lane = 0; lane < Lanes; ++lane) {
            EXPECT_EQ(r.v[aliasing_offset][lane],
                      ((exec_mask >> lane) & 1) ? want[lane] : input.v[aliasing_offset][lane]);
          }
        }
      }
    }
  }
}

// Compare exact SIMD results with the inherited scalar model over arbitrary encodings.
// Loose has a separate mathematical reference below: native intermediate rounding and
// flushing need not match this scalar expression, including the sign of overflow.
template <int Lanes, bool Accumulate, typename Call> void check_dot2_simd(Call call) {
  std::minstd_rand random;
  auto word = [&] {
    const uint32_t lo = uint32_t(random() >> 7);
    const uint32_t hi = uint32_t(random() >> 7);
    return lo ^ (hi << 16);
  };
  auto cpus = supported_cpu_levels();
  constexpr uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int scenario = 0; scenario < 128; ++scenario) {
    Registers<4, Lanes> input;
    for (int reg = 0; reg < 4; ++reg) {
      for (int lane = 0; lane < Lanes; ++lane) {
        input.v[reg][lane] = word();
      }
    }
    uint64_t instruction_flags = Accumulate ? 0 : word() & dot2_modifiers;
    if (scenario % 4 == 0) {
      instruction_flags |= dpp_modes[1];
    }
    auto exec_mask = exec_mask_for_case<Lanes>(scenario % 5);
    int aliasing_offset = scenario % 4;
    auto reference = input;
    uint32_t status = 0x80000055U;
    ASSERT_EQ((invoke_dot<Accumulate, true>(call, semantics, exec_mask, instruction_flags,
                                            reference.v + aliasing_offset, reference.v,
                                            reference.v + 1, reference.v + 2, &status)),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint64_t cpu : cpus) {
      auto actual = input;
      SCOPED_TRACE(::testing::Message() << scenario << '/' << cpu);
      ASSERT_EQ((invoke_dot<Accumulate, true>(call, cpu | semantics, exec_mask, instruction_flags,
                                              actual.v + aliasing_offset, actual.v, actual.v + 1,
                                              actual.v + 2, &status)),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < Lanes; ++lane) {
        ASSERT_EQ(actual.v[aliasing_offset][lane], reference.v[aliasing_offset][lane]) << lane;
      }
      actual.expect_preserved(input, aliasing_offset, 1);
      EXPECT_EQ(status, 0x80000055U);
    }
  }
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support for the supplied entry point.
template <int Lanes, bool Bf16, bool Gfx12, bool Accumulate = false, typename Call>
void check_dot2(Call call) {
  check_dot2_simd<Lanes, Accumulate>(call);
  check_loose_dot<Lanes, Accumulate, true>(
      call, dot2_inputs<Lanes, Bf16, false>(),
      [](uint32_t actual, uint32_t a, uint32_t b, uint32_t c, uint32_t, uint64_t,
         uint32_t instruction_flags) {
        c &= instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C ? 0x7fffffffU : ~0U;
        double sum = std::bit_cast<float>(
            c ^ (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C ? 0x80000000U : 0));
        for (int term = 0; term < 2; ++term) {
          int sa = term ? (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_A_LOW ? 0 : 16)
                        : (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_A_HIGH ? 16 : 0);
          int sb = term ? (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_B_LOW ? 0 : 16)
                        : (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_B_HIGH ? 16 : 0);
          uint16_t x = uint16_t(a >> sa), y = uint16_t(b >> sb);
          if (instruction_flags &
              (term ? RJ_INTERNAL_ARITH_DOT_NEG_HI_A : RJ_INTERNAL_ARITH_DOT_NEG_LO_A)) {
            x ^= 0x8000;
          }
          if (instruction_flags &
              (term ? RJ_INTERNAL_ARITH_DOT_NEG_HI_B : RJ_INTERNAL_ARITH_DOT_NEG_LO_B)) {
            y ^= 0x8000;
          }
          sum += double(Bf16 ? bf16_value(x) : f16_value(x)) *
                 double(Bf16 ? bf16_value(y) : f16_value(y));
        }
        expect_f32(actual, float(sum), RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, /*atol=*/2e-6,
                   /*rtol=*/2e-7);
      },
      Accumulate ? 0 : dot2_modifiers, true);
  if constexpr (Gfx12) {
    check_exact_dot2_preserving_status<Lanes, Accumulate, Gfx12>(call, Bf16 ? gfx12_bf16_cases
                                                                            : gfx12_f16_cases);
  } else {
    check_exact_dot2_preserving_status<Lanes, Accumulate, Gfx12>(call, Bf16 ? gfx11_bf16_cases
                                                                            : gfx11_f16_cases);
  }
}

// One active lane per exceptional input: a signaling NaN factor, Inf * 0, an overflow (or, for
// FP16 with FP32 output, an inexact sum at FLT_MAX), and a subnormal factor. Each seed must
// survive exactly in both strict modes; mode 2 also runs without storage.
struct Dot2StatusCase {
  uint32_t a, b, c, expected;
};

template <typename Mask, typename Call>
void expect_dot2_status_preserved(Call call, const Dot2StatusCase (&cases)[4]) {
  constexpr int lane = sizeof(Mask) * 8 - 1;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (const auto &c : cases) {
        for (uint32_t seed : {0x00u, 0x7fu, 0x2au, 0x55u}) {
          for (bool storage : {true, false}) {
            if (!storage &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
              continue;
            }
            uint32_t a[64]{}, b[64]{}, acc[64], d[64];
            std::fill_n(acc, 64, 0xdeadbeefu);
            std::fill_n(d, 64, 0xdeadbeefu);
            a[lane] = c.a;
            b[lane] = c.b;
            acc[lane] = c.c;
            uint32_t status = seed;
            SCOPED_TRACE(::testing::Message() << std::hex << cpu << '/' << semantics << '/' << c.a
                                              << '/' << seed << '/' << storage);
            ASSERT_EQ(
                call(cpu | semantics, Mask(1) << lane, a, b, acc, d, storage ? &status : nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(d[lane], c.expected);
            EXPECT_EQ(d[0], 0xdeadbeefu);
            EXPECT_EQ(status, seed);
          }
        }
      }
    }
  }
}

template <typename Mask, typename Fn> auto dot2_call(Fn fn) {
  return [fn](uint64_t flags, Mask exec, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d,
              uint32_t *status) {
    const uint32_t *ap = a, *bp = b, *cp = c;
    uint32_t *dp = d;
    return fn(flags, exec, 0, &dp, &ap, &bp, &cp, status);
  };
}

template <typename Mask, typename Fn> auto dot2acc_call(Fn fn) {
  return [fn](uint64_t flags, Mask exec, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d,
              uint32_t *status) {
    std::copy_n(c, 64, d);
    const uint32_t *ap = a, *bp = b;
    uint32_t *dp = d;
    return fn(flags, exec, 0, &dp, &ap, &bp, status);
  };
}

// Native BF16 input/accumulator flushing is an intentional Loose policy.
TEST(Dot2F32Bf16W32Gfx12, LooseNativeFlushing) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool tiny_c : {false, true}) {
      Registers<4, 32> r{};
      r.v[0][0] = tiny_c ? 0 : 0x0000007fU;
      r.v[1][0] = tiny_c ? 0 : 0x00007f00U;
      r.v[2][0] = tiny_c ? 1U : 0;
      ASSERT_EQ(rj_internal_arith_v_dot2_f32_bf16_w32_gfx12(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                                            ~0U, 0, r.v + 3, r.v, r.v + 1, r.v + 2,
                                                            nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16)
      const bool native = (cpu & RJ_INTERNAL_CPU_LEVEL_MASK) >= RJ_INTERNAL_CPU_X86_64_ZEN4;
#else
      const bool native = false;
#endif
      EXPECT_EQ(r.v[3][0], native ? 0 : tiny_c ? 1U : 0x3ffe0000U) << cpu;
    }
  }
}

// RX 6800 XT captures: rdna-full-silicon-audit-1203/out3_gfx1030.txt, 3B.
// The 2^-28 residual distinguishes compensated accumulation from a rounded
// FP64 pair sum. Rotate it among different lanes and include sparse masks.
TEST(Dot2F32F16Gfx1030, CapturedCancellationResidualAndMasks) {
  const Dot2Case cases[] = {
      {0x04007400u, 0x04007400u, 0xcd800000u, 0x31800000u},
      {0x3c003c00u, 0x3c003c00u, 0xc0000000u, 0x00000000u},
      {0x00010001u, 0x3c003c00u, 0x00000000u, 0x34000000u},
      {0xa62c848cu, 0xd59063afu, 0x8090c2a7u, 0x4004f509u}, // retained sticky-bit witness
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : hardware_semantics()) {
      for (int rotation = 0; rotation < 4; ++rotation) {
        for (uint64_t mask : {UINT64_MAX, UINT64_C(0x8000000180018001)}) {
          for (int lanes : {32, 64}) {
            const uint64_t exec = mask & (lanes == 32 ? UINT64_C(0xffffffff) : UINT64_MAX);
            for (bool accumulate : {false, true}) {
              uint32_t a[64], b[64], c[64], d[64];
              for (int lane = 0; lane < 64; ++lane) {
                const Dot2Case &tc = cases[(rotation + lane + lane / 16) % 4];
                a[lane] = tc.a;
                b[lane] = tc.b;
                c[lane] = tc.c;
                d[lane] = accumulate ? tc.c : 0xdeadbeefu;
              }
              const uint32_t *ap = a, *bp = b, *cp = accumulate ? d : c;
              uint32_t *dp = d;
              uint32_t status = 0x55;
              const uint32_t result =
                  lanes == 32 ? rj_internal_arith_v_dot2_f32_f16_w32_gfx1030(
                                    cpu | semantics, uint32_t(exec), 0, &dp, &ap, &bp, &cp, &status)
                              : rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(
                                    cpu | semantics, exec, 0, &dp, &ap, &bp, &cp, &status);
              ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(status, 0x55u);
              for (int lane = 0; lane < 64; ++lane) {
                const Dot2Case &tc = cases[(rotation + lane + lane / 16) % 4];
                EXPECT_EQ(d[lane],
                          (exec >> lane) & 1 ? tc.expected : (accumulate ? tc.c : 0xdeadbeefu));
              }
            }
          }
        }
      }
    }
  }
}

} // namespace

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W32Gfx12, Arithmetic) {
  check_dot2<32, false, true, false>(rj_internal_arith_v_dot2_f32_f16_w32_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W32Gfx12, Arithmetic) {
  check_dot2<32, true, true, false>(rj_internal_arith_v_dot2_f32_bf16_w32_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W32Gfx11, Arithmetic) {
  check_dot2<32, false, false, false>(rj_internal_arith_v_dot2_f32_f16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W32Gfx11, Arithmetic) {
  check_dot2<32, true, false, false>(rj_internal_arith_v_dot2_f32_bf16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2AccF32F16W32, Arithmetic) {
  check_dot2<32, false, false, true>(rj_internal_arith_v_dot2acc_f32_f16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W64Gfx12, Arithmetic) {
  check_dot2<64, false, true, false>(rj_internal_arith_v_dot2_f32_f16_w64_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W64Gfx12, Arithmetic) {
  check_dot2<64, true, true, false>(rj_internal_arith_v_dot2_f32_bf16_w64_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W64Gfx11, Arithmetic) {
  check_dot2<64, false, false, false>(rj_internal_arith_v_dot2_f32_f16_w64);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W64Gfx11, Arithmetic) {
  check_dot2<64, true, false, false>(rj_internal_arith_v_dot2_f32_bf16_w64);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2AccF32F16W64, Arithmetic) {
  check_dot2<64, false, false, true>(rj_internal_arith_v_dot2acc_f32_f16_w64);
}

// FP16 sNaN 0x7d00, Inf * 0, FLT_MAX + 2 * 65504^2 (inexact) and a subnormal factor.
TEST(Dot2StatusPreserving, F32OutputF16ExceptionalInputsKeepSeedExactly) {
  const Dot2StatusCase rdna3_4[] = {{0x3c007d00, 0x3c003c00, 0, 0xffc00a3d},
                                    {0x3c007c00, 0x3c000000, 0, 0xffc00000},
                                    {0x7bff7bff, 0x7bff7bff, 0x7f7fffff, 0x7f7fffff},
                                    {0x00010001, 0x3c003c00, 0, 0x34000000}};
  const Dot2StatusCase gfx1030[] = {{0x3c007d00, 0x3c003c00, 0, 0x7fe00000},
                                    {0x3c007c00, 0x3c000000, 0, 0xffc00000},
                                    {0x7bff7bff, 0x7bff7bff, 0x7f7fffff, 0x7f7fffff},
                                    {0x00010001, 0x3c003c00, 0, 0x34000000}};
  expect_dot2_status_preserved<uint32_t>(dot2_call<uint32_t>(rj_internal_arith_v_dot2_f32_f16_w32),
                                         rdna3_4);
  expect_dot2_status_preserved<uint64_t>(
      dot2_call<uint64_t>(rj_internal_arith_v_dot2_f32_f16_w64_gfx12), rdna3_4);
  expect_dot2_status_preserved<uint32_t>(
      dot2acc_call<uint32_t>(rj_internal_arith_v_dot2acc_f32_f16_w32), rdna3_4);
  expect_dot2_status_preserved<uint32_t>(
      dot2_call<uint32_t>(rj_internal_arith_v_dot2_f32_f16_w32_gfx1030), gfx1030);
  expect_dot2_status_preserved<uint64_t>(
      dot2_call<uint64_t>(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030), gfx1030);
}

// BF16 sNaN 0x7f81, Inf * 0, overflow of two maximal products, and a subnormal factor.
TEST(Dot2StatusPreserving, F32OutputBf16ExceptionalInputsKeepSeedExactly) {
  const Dot2StatusCase gfx11[] = {{0x3f807f81, 0x3f803f80, 0, 0xffc00a3d},
                                  {0x3f807f80, 0x3f800000, 0, 0xffc00000},
                                  {0x7f7f7f7f, 0x7f7f7f7f, 0, 0x7f800000},
                                  {0x00010001, 0x3f803f80, 0, 0}};
  const Dot2StatusCase gfx12[] = {{0x3f807f81, 0x3f803f80, 0, 0xffc00a3d},
                                  {0x3f807f80, 0x3f800000, 0, 0xffc00000},
                                  {0x7f7f7f7f, 0x7f7f7f7f, 0, 0x7f800000},
                                  {0x00010001, 0x3f803f80, 0, 0x00020000}};
  expect_dot2_status_preserved<uint32_t>(dot2_call<uint32_t>(rj_internal_arith_v_dot2_f32_bf16_w32),
                                         gfx11);
  expect_dot2_status_preserved<uint64_t>(
      dot2_call<uint64_t>(rj_internal_arith_v_dot2_f32_bf16_w64_gfx12), gfx12);
}

// True16 outputs keep the unselected high half of D (0xdead here).
TEST(Dot2StatusPreserving, True16ExceptionalInputsKeepSeedExactly) {
  const Dot2StatusCase f16[] = {{0x3c007d00, 0x3c003c00, 0, 0xdeadfe3d},
                                {0x3c007c00, 0x3c000000, 0, 0xdeadfe00},
                                {0x7bff7bff, 0x7bff7bff, 0, 0xdead7c00},
                                {0x00010001, 0x3c003c00, 0, 0xdead0002}};
  const Dot2StatusCase bf16_gfx11[] = {{0x3f807f81, 0x3f803f80, 0, 0xdeadfffd},
                                       {0x3f807f80, 0x3f800000, 0, 0xdeadffc0},
                                       {0x7f7f7f7f, 0x7f7f7f7f, 0, 0xdead7f80},
                                       {0x00010001, 0x3f803f80, 0, 0xdead0000}};
  const Dot2StatusCase bf16_gfx12[] = {{0x3f807f81, 0x3f803f80, 0, 0xdeadfffd},
                                       {0x3f807f80, 0x3f800000, 0, 0xdeadffc0},
                                       {0x7f7f7f7f, 0x7f7f7f7f, 0, 0xdead7f80},
                                       {0x00010001, 0x3f803f80, 0, 0xdead0002}};
  expect_dot2_status_preserved<uint32_t>(dot2_call<uint32_t>(rj_internal_arith_v_dot2_f16_f16_w32),
                                         f16);
  expect_dot2_status_preserved<uint64_t>(
      dot2_call<uint64_t>(rj_internal_arith_v_dot2_f16_f16_w64_gfx12), f16);
  expect_dot2_status_preserved<uint64_t>(
      dot2_call<uint64_t>(rj_internal_arith_v_dot2_bf16_bf16_w64), bf16_gfx11);
  expect_dot2_status_preserved<uint32_t>(
      dot2_call<uint32_t>(rj_internal_arith_v_dot2_bf16_bf16_w32_gfx12), bf16_gfx12);
}

TEST(Dot2Gfx1030, AccumulatorFlushNaNPriorityAndSignedZero) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (auto policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      uint32_t a[64]{}, b[64]{}, c[64]{};
      a[63] = 0x071f11c1;
      b[63] = 0x0c630d22;
      c[63] = 0x006b4654;
      a[32] = 0xfe557c11;
      b[32] = 0x7c003c00;
      c[32] = 0xff800003;
      a[1] = 0x80008000;
      b[1] = 0x3c003c00;
      c[1] = 0x80000000;
      // Zero products still flush a subnormal accumulator.
      a[2] = 0x80008000;
      b[2] = 0x3c003c00;
      c[2] = 0x807fffff;
      const uint32_t *ap = a, *bp = b, *cp = c;
      uint32_t *d = c, status = 0x55;
      const auto exec = (1ULL << 63) | (1ULL << 32) | 6;
      ASSERT_EQ(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(
                    cpu | policy, exec, RJ_INTERNAL_ARITH_DOT_CLAMP, &d, &ap, &bp, &cp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(c[63], 0x3485c106u);
      EXPECT_EQ(c[32], 0x7fc22000u);
      EXPECT_EQ(c[1], 0x80000000u);
      EXPECT_EQ(c[2], 0x80000000u);
      EXPECT_EQ(status, 0x55u);
    }
  }
}

TEST(Dot2Gfx1030, ExplicitLooseRetainsPairSumAndAliasedAccumulator) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    uint32_t a[64]{}, b[64]{}, result[64]{};
    const uint32_t *ap = a, *bp = b;
    a[0] = a[63] = 0x071f11c1;
    b[0] = b[63] = 0x0c630d22;
    result[0] = result[63] = 0x006b4654;
    uint32_t status = 0x55, *d = result;
    const uint32_t *c = result;
    ASSERT_EQ(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                                           0x8000000000000001ULL, 0, &d, &ap, &bp,
                                                           &c, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(result[0], 0x3485c106u);
    EXPECT_EQ(result[63], 0x3485c106u);
    EXPECT_EQ(status, 0x55u);
  }
}

// gfx1030 DOT2C returns the exact 2^28 + 2^-28 - 2^28 = 2^-28 in modes 2 and 3 (DOT ignores
// guest MODE). BestEffort uses the same exact path; only Loose keeps the host FP32 pair sum (+0).
TEST(Dot2Gfx1030, BestEffortMatchesStrictAndOnlyLooseUsesPairSum) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (auto policy :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      const uint32_t expected =
          policy == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? 0x00000000u : 0x31800000u;
      for (bool wave64 : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "policy " << policy << " wave64 " << wave64);
        uint32_t a[64], c[64];
        std::fill_n(a, 64, 0x04007400u);
        std::fill_n(c, 64, 0xcd800000u);
        const unsigned last = wave64 ? 63 : 31;
        const uint32_t *ap = a, *bp = a, *cp = c;
        uint32_t status = 0x55, *d = c;
        ASSERT_EQ(wave64 ? rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(
                               cpu | policy, (1ULL << last) | 1, 0, &d, &ap, &bp, &cp, &status)
                         : rj_internal_arith_v_dot2_f32_f16_w32_gfx1030(
                               cpu | policy, (1U << last) | 1, 0, &d, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(c[0], expected);
        EXPECT_EQ(c[1], 0xcd800000u);
        EXPECT_EQ(c[last], expected);
        EXPECT_EQ(status, 0x55u);
      }
    }
  }
}

TEST(Dot2Gfx1030, RoutedInactiveSourceAndAliasedAccumulator) {
  constexpr uint64_t route = RJ_INTERNAL_ARITH_DPP16 |
                             (0x111ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                             RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
  const uint64_t active = uint64_t{1} << 63;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto policy :
         {RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      uint32_t a[64]{}, b[64]{}, accum[64]{};
      a[62] = b[63] = 0x3c003c00;
      const uint32_t *ap = a, *bp = b, *cp = accum;
      uint32_t status = 0x55, *dest = accum;
      accum[63] = 0xff812345;
      ASSERT_EQ(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(cpu | policy, active, route, &dest,
                                                             &ap, &bp, &cp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(accum[63], 0xff812345u);
      accum[63] = 0x3f800000u;
      ASSERT_EQ(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(cpu | policy, active,
                                                             route | RJ_INTERNAL_ARITH_DPP_FI,
                                                             &dest, &ap, &bp, &cp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(accum[63], 0x40400000u);
      EXPECT_EQ(accum[62], 0u);
      EXPECT_EQ(status, 0x55u);
    }
  }
}

// gfx1030 capture, 2026-12-09 (RX 6800 XT): DOT2, DOT2 clamp and DOT2C, MODE 0xf0/0x00/0x30/0xc0.
// Dot2F32F16Gfx1030.CapturedSignedZeroSums covers modes 1 and 2; this adds mode 3 status
// preservation, single-lane EXEC and DOT2C's D=C aliasing.
TEST(Dot2Gfx1030, SignedZeroCaptureInMode3) {
  struct Row {
    uint32_t a, b, c, expected;
  };
  const Row rows[] = {
      {0x80008000, 0x3c003c00, 0x80000000, 0x80000000},
      {0x80008000, 0x3c003c00, 0x807fffff, 0x80000000},
      {0x80008000, 0x3c003c00, 0x00000000, 0x00000000},
      {0x80008000, 0x3c003c00, 0x007fffff, 0x00000000},
      {0x00000000, 0x3c003c00, 0x80000000, 0x00000000},
      {0x00000000, 0x3c003c00, 0x807fffff, 0x00000000},
      {0x80000000, 0x3c003c00, 0x80000000, 0x00000000},
      {0xbc003c00, 0x3c003c00, 0x80000000, 0x00000000},
      {0x80008000, 0x3c003c00, 0xbf800000, 0xbf800000},
  };
  constexpr unsigned row_count = sizeof(rows) / sizeof(rows[0]);
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      for (uint32_t modifiers : {0U, uint32_t{RJ_INTERNAL_ARITH_DOT_CLAMP}}) {
        for (bool wave64 : {false, true}) {
          // DOT2C has no separate entry; it is DOT2 with D aliasing C.
          for (bool dot2c : {false, true}) {
            for (unsigned r = 0; r < row_count; ++r) {
              SCOPED_TRACE(::testing::Message()
                           << "cpu " << cpu << " policy " << policy << " modifiers " << modifiers
                           << " wave64 " << wave64 << " dot2c " << dot2c << " row " << r);
              // One active lane per row, in the upper half for Wave64.
              const unsigned lane = wave64 ? 32 + r : r;
              uint32_t a[64]{}, b[64]{}, c[64]{}, d[64];
              std::fill_n(d, 64, 0xdeadbeefu);
              a[lane] = rows[r].a;
              b[lane] = rows[r].b;
              c[lane] = rows[r].c;
              const uint32_t *ap = a, *bp = b, *cp = c;
              uint32_t *dp = dot2c ? c : d, status = 0x55;
              ASSERT_EQ(
                  wave64 ? rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(
                               cpu | policy, 1ULL << lane, modifiers, &dp, &ap, &bp, &cp, &status)
                         : rj_internal_arith_v_dot2_f32_f16_w32_gfx1030(
                               cpu | policy, 1U << lane, modifiers, &dp, &ap, &bp, &cp, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
              EXPECT_EQ(dp[lane], rows[r].expected);
              EXPECT_EQ(dp[lane ^ 1], dot2c ? 0u : 0xdeadbeefu);
              EXPECT_EQ(status, 0x55u);
            }
          }
        }
      }
    }
  }
}

TEST(Dot2AccF32F16W32, Dpp16SignBitsSelectIndependentHalves) {
  constexpr uint64_t route = RJ_INTERNAL_ARITH_DPP16 |
                             (0xe4ULL << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT) |
                             RJ_INTERNAL_ARITH_DPP_ROW_MASK | RJ_INTERNAL_ARITH_DPP_BANK_MASK;
  // RX 7900 DOT2ACC DPP16 with each of its four sign bits in isolation.
  uint32_t a[32]{0x7bff03ff}, b[32]{0x04003c00}, d[32]{};
  const uint32_t *ap = a, *bp = b;
  uint32_t *dest = d, status = 0x55;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto sign : {RJ_INTERNAL_ARITH_DOT_NEG_LO_A, RJ_INTERNAL_ARITH_DOT_NEG_LO_B,
                      RJ_INTERNAL_ARITH_DOT_NEG_HI_A, RJ_INTERNAL_ARITH_DOT_NEG_HI_B}) {
      d[0] = 0x80000000;
      ASSERT_EQ(rj_internal_arith_v_dot2acc_f32_f16_w32(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1,
                    route | sign, &dest, &ap, &bp, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(d[0], (sign & (RJ_INTERNAL_ARITH_DOT_NEG_LO_A | RJ_INTERNAL_ARITH_DOT_NEG_LO_B))
                          ? 0x407fdf01u
                          : 0xc07fdf00u);
      EXPECT_EQ(status, 0x55u);
    }
  }
}

// Check RDNA2 (gfx1030) FP16 DOT2 across scalar/AVX2/AVX-512, Wave32/Wave64, modifiers, DPP,
// aliasing, Loose, and status-preserving exact modes 1-3.
template <int Lanes, typename Call> void check_dot2_gfx1030(Call call) {
  check_dot2_simd<Lanes, false>(call);
  check_loose_dot<Lanes, false, true>(
      call, dot2_inputs<Lanes, false, false>(),
      [](uint32_t actual, uint32_t a, uint32_t b, uint32_t c, uint32_t, uint64_t,
         uint32_t instruction_flags) {
        c &= instruction_flags & RJ_INTERNAL_ARITH_DOT_ABS_C ? 0x7fffffffU : ~0U;
        double sum = std::bit_cast<float>(
            c ^ (instruction_flags & RJ_INTERNAL_ARITH_DOT_NEG_C ? 0x80000000U : 0));
        for (int term = 0; term < 2; ++term) {
          int sa = term ? (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_A_LOW ? 0 : 16)
                        : (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_A_HIGH ? 16 : 0);
          int sb = term ? (instruction_flags & RJ_INTERNAL_ARITH_DOT_HI_B_LOW ? 0 : 16)
                        : (instruction_flags & RJ_INTERNAL_ARITH_DOT_LO_B_HIGH ? 16 : 0);
          uint16_t x = uint16_t(a >> sa), y = uint16_t(b >> sb);
          if (instruction_flags &
              (term ? RJ_INTERNAL_ARITH_DOT_NEG_HI_A : RJ_INTERNAL_ARITH_DOT_NEG_LO_A)) {
            x ^= 0x8000;
          }
          if (instruction_flags &
              (term ? RJ_INTERNAL_ARITH_DOT_NEG_HI_B : RJ_INTERNAL_ARITH_DOT_NEG_LO_B)) {
            y ^= 0x8000;
          }
          sum += double(f16_value(x)) * double(f16_value(y));
        }
        expect_f32(actual, float(sum), RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, /*atol=*/2e-6,
                   /*rtol=*/2e-7);
      },
      dot2_modifiers, true);
  check_exact_dot2_preserving_status<Lanes, false, false>(call, gfx1030_f16_cases);
}

TEST(Dot2F32F16W32Gfx1030, Arithmetic) {
  check_dot2_gfx1030<32>(rj_internal_arith_v_dot2_f32_f16_w32_gfx1030);
}

TEST(Dot2F32F16W64Gfx1030, Arithmetic) {
  check_dot2_gfx1030<64>(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030);
}

// Verify gfx1030-specific hardware contracts from RX 6800 XT captures:
// - hw2-gfx1030/v_dot2_f32_f16__neg_lo.{in,out} lane 2904 (NEG_LO_A flips NaN sign before widening)
// - hw2-gfx1030/v_dot2_f32_f16__clamp.{in,out} lanes 1, 3, 4, 6 (CLAMP is ignored)
// - hw2-gfx1030/v_dot2_f32_f16__e64.{in,out} lane 9 (0*Inf -> 0xffc00000), lane 981 (+0.0)
// - finite overflow threshold, non-uniform Wave64 lane 63, ignored guest FP flags, invalid flags.
TEST(Dot2F32F16Gfx1030, HardwareEdgeCasesAndContracts) {
  auto run_wave = []<int Lanes>(auto call) {
    using Mask = WaveMask<Lanes>;
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t sem : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        const uint64_t all_ignored_fp =
            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
            RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP16_OVFL;
        const uint64_t flags = cpu | sem | all_ignored_fp;

        // 1) Non-uniform lanes across the entire wave (including lane 31 and lane 63 for Wave64).
        Registers<4, Lanes> r{};
        uint32_t expected[Lanes];
        for (int lane = 0; lane < Lanes; ++lane) {
          const auto &tc = gfx1030_f16_cases[lane % 16];
          r.v[0][lane] = tc.a;
          r.v[1][lane] = tc.b;
          r.v[2][lane] = tc.c;
          r.v[3][lane] = 0xdeadbeefU;
          expected[lane] = tc.expected;
        }
        // Override specific lanes including the last lane (31 or 63) with distinct edge cases:
        // lane 0: 0 * Inf -> 0xffc00000 (hw2-gfx1030/v_dot2_f32_f16__e64 lane 9)
        r.v[0][0] = 0x80017c00U;
        r.v[1][0] = 0x3c000000U;
        r.v[2][0] = 0x00000000U;
        expected[0] = 0xffc00000U;
        // lane 1: exact cancellation to +0.0 (hw2-gfx1030/v_dot2_f32_f16__e64 lane 981)
        r.v[0][1] = 0xbc008000U;
        r.v[1][1] = 0x3c000000U;
        r.v[2][1] = 0x3f800000U;
        expected[1] = 0x00000000U;
        // lane 2: c = FLT_MAX + positive dot stays finite (below overflow threshold 2^128 - 2^103)
        r.v[0][2] = 0x3c003c00U;
        r.v[1][2] = 0x3c003c00U;
        r.v[2][2] = 0x7f7fffffU;
        expected[2] = 0x7f7fffffU;
        // last lane (31 / 63): diff_e=127 sticky bit (lane 3268) to guard upper-half SIMD lanes
        r.v[0][Lanes - 1] = 0xa62c848cU;
        r.v[1][Lanes - 1] = 0xd59063afU;
        r.v[2][Lanes - 1] = 0x8090c2a7U;
        expected[Lanes - 1] = 0x4004f509U;

        uint32_t status = 0x55U;
        ASSERT_EQ(call(flags, ~Mask(0), 0, r.v + 3, r.v, r.v + 1, r.v + 2, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x55U);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(r.v[3][lane], expected[lane]) << cpu << '/' << sem << "/lane=" << lane;
        }

        // 2) NEG_LO_A flips sign bit of NaN before widening (v_dot2_f32_f16__neg_lo lane 2904).
        Registers<4, Lanes> neg_r{};
        neg_r.v[0][Lanes - 1] = 0x8b5f7e51U;
        neg_r.v[1][Lanes - 1] = 0x741e07e5U;
        neg_r.v[2][Lanes - 1] = 0x3e955606U;
        ASSERT_EQ(call(flags, Mask(1) << (Lanes - 1), RJ_INTERNAL_ARITH_DOT_NEG_LO_A, neg_r.v + 3,
                       neg_r.v, neg_r.v + 1, neg_r.v + 2, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(neg_r.v[3][Lanes - 1], 0xffca2000U);

        // 3) CLAMP is ignored (v_dot2_f32_f16__clamp lanes 1, 3, 4, 6).
        Registers<4, Lanes> cl_r{};
        cl_r.v[0][0] = 0xbc008000U;
        cl_r.v[1][0] = 0x3c000000U;
        cl_r.v[2][0] = 0x00000000U; // -1.0 -> 0xbf800000
        cl_r.v[0][1] = 0x7bff83ffU;
        cl_r.v[1][1] = 0x3c000000U;
        cl_r.v[2][1] = 0x00000000U; // 65504.0 -> 0x477fe000
        cl_r.v[0][2] = 0x7c000400U;
        cl_r.v[1][2] = 0x3c000000U;
        cl_r.v[2][2] = 0x00000000U; // +Inf -> 0x7f800000
        cl_r.v[0][3] = 0x7e00bc00U;
        cl_r.v[1][3] = 0x3c000000U;
        cl_r.v[2][3] = 0x00000000U; // +qNaN -> 0x7fc00000
        ASSERT_EQ(call(flags, Mask(0xf), RJ_INTERNAL_ARITH_DOT_CLAMP, cl_r.v + 3, cl_r.v,
                       cl_r.v + 1, cl_r.v + 2, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(cl_r.v[3][0], 0xbf800000U);
        EXPECT_EQ(cl_r.v[3][1], 0x477fe000U);
        EXPECT_EQ(cl_r.v[3][2], 0x7f800000U);
        EXPECT_EQ(cl_r.v[3][3], 0x7fc00000U);

        // 4) Invalid instruction_flags leave D and trapsts untouched; mode 3 leaves trapsts alone.
        Registers<4, Lanes> err_r{};
        err_r.v[3][0] = 0x12345678U;
        EXPECT_EQ(call(flags, ~Mask(0), 1ULL << 11, err_r.v + 3, err_r.v, err_r.v + 1, err_r.v + 2,
                       &status),
                  RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
        EXPECT_EQ(err_r.v[3][0], 0x12345678U);
        err_r.v[0][0] = err_r.v[1][0] = 0x3c003c00U;
        err_r.v[2][0] = 0;
        EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, ~Mask(0),
                       0, err_r.v + 3, err_r.v, err_r.v + 1, err_r.v + 2, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(err_r.v[3][0], 0x40000000U);
        EXPECT_EQ(status, 0x55U);
      }
    }
  };
  run_wave.template operator()<32>(rj_internal_arith_v_dot2_f32_f16_w32_gfx1030);
  run_wave.template operator()<64>(rj_internal_arith_v_dot2_f32_f16_w64_gfx1030);
}

// gfx1030 capture, 2026-12-09: identical under MODE 0xf0/0x00/0x30/0xc0, with and without CLAMP.
TEST(Dot2F32F16Gfx1030, CapturedSignedZeroSums) {
  const Dot2Case cases[] = {
      {0x80008000u, 0x3c003c00u, 0x80000000u, 0x80000000u},
      {0x80008000u, 0x3c003c00u, 0x807fffffu, 0x80000000u},
      {0x80008000u, 0x3c003c00u, 0x00000000u, 0x00000000u},
      {0x80008000u, 0x3c003c00u, 0x007fffffu, 0x00000000u},
      {0x00000000u, 0x3c003c00u, 0x80000000u, 0x00000000u},
      {0x00000000u, 0x3c003c00u, 0x807fffffu, 0x00000000u},
      {0x80000000u, 0x3c003c00u, 0x80000000u, 0x00000000u},
      {0xbc003c00u, 0x3c003c00u, 0x80000000u, 0x00000000u},
      {0x80008000u, 0x3c003c00u, 0xbf800000u, 0xbf800000u},
  };
  constexpr int kCases = sizeof(cases) / sizeof(cases[0]);
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (uint64_t instruction_flags : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_DOT_CLAMP)}) {
        for (int lanes : {32, 64}) {
          uint32_t a[64], b[64], c[64], d[64];
          for (int lane = 0; lane < 64; ++lane) {
            const Dot2Case &tc = cases[lane % kCases];
            a[lane] = tc.a;
            b[lane] = tc.b;
            c[lane] = tc.c;
            d[lane] = 0xdeadbeefu;
          }
          const uint32_t *ap = a, *bp = b, *cp = c;
          uint32_t *dp = d;
          uint32_t status = 0x55;
          const uint64_t flags = cpu | semantics;
          const int result =
              lanes == 32
                  ? rj_internal_arith_v_dot2_f32_f16_w32_gfx1030(flags, ~0u, instruction_flags, &dp,
                                                                 &ap, &bp, &cp, &status)
                  : rj_internal_arith_v_dot2_f32_f16_w64_gfx1030(
                        flags, ~UINT64_C(0), instruction_flags, &dp, &ap, &bp, &cp, &status);
          ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x55u);
          for (int lane = 0; lane < 64; ++lane) {
            EXPECT_EQ(d[lane], lane < lanes ? cases[lane % kCases].expected : 0xdeadbeefu)
                << cpu << '/' << semantics << '/' << instruction_flags << "/lane=" << lane;
          }
        }
      }
    }
  }
}
