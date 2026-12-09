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

#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

static const uint32_t dot2_modifiers =
    RJ_ARITH_DOT_NEG_LO_A | RJ_ARITH_DOT_NEG_LO_B | RJ_ARITH_DOT_NEG_C | RJ_ARITH_DOT_NEG_HI_A |
    RJ_ARITH_DOT_NEG_HI_B | RJ_ARITH_DOT_LO_A_HIGH | RJ_ARITH_DOT_LO_B_HIGH |
    RJ_ARITH_DOT_HI_A_LOW | RJ_ARITH_DOT_HI_B_LOW | RJ_ARITH_DOT_CLAMP | RJ_ARITH_DOT_ABS_C;

// Undo A sign modifiers so stored DOT2 cases exercise the requested instruction flags.
uint32_t undo_dot2_a(uint32_t a, uint32_t instruction_flags) {
  a ^= (instruction_flags & RJ_ARITH_DOT_NEG_LO_A ? 0x8000U : 0) |
       (instruction_flags & RJ_ARITH_DOT_NEG_HI_A ? 0x80000000U : 0);
  if ((instruction_flags & (RJ_ARITH_DOT_LO_A_HIGH | RJ_ARITH_DOT_HI_A_LOW)) ==
      (RJ_ARITH_DOT_LO_A_HIGH | RJ_ARITH_DOT_HI_A_LOW)) {
    a = (a << 16) | (a >> 16);
  }
  return a;
}

// Undo B sign modifiers so stored DOT2 cases exercise the requested instruction flags.
uint32_t undo_dot2_b(uint32_t b, uint32_t instruction_flags) {
  b ^= (instruction_flags & RJ_ARITH_DOT_NEG_LO_B ? 0x8000U : 0) |
       (instruction_flags & RJ_ARITH_DOT_NEG_HI_B ? 0x80000000U : 0);
  if ((instruction_flags & (RJ_ARITH_DOT_LO_B_HIGH | RJ_ARITH_DOT_HI_B_LOW)) ==
      (RJ_ARITH_DOT_LO_B_HIGH | RJ_ARITH_DOT_HI_B_LOW)) {
    b = (b << 16) | (b >> 16);
  }
  return b;
}

// Check stored exact DOT2 cases across CPU levels and modifier encodings for the supplied entry
// point.
template <int Lanes, bool Accumulate, bool Gfx12, typename Call>
void check_exact_dot2(Call call, const Dot2Case (&cases)[16]) {
  using Mask = WaveMask<Lanes>;
  const uint32_t modifiers[] = {0,
                                RJ_ARITH_DOT_NEG_LO_A,
                                RJ_ARITH_DOT_NEG_HI_B,
                                RJ_ARITH_DOT_NEG_C,
                                dot2_modifiers & ~RJ_ARITH_DOT_ABS_C,
                                RJ_ARITH_DOT_CLAMP,
                                RJ_ARITH_DOT_LO_A_HIGH,
                                RJ_ARITH_DOT_LO_B_HIGH,
                                RJ_ARITH_DOT_HI_A_LOW,
                                RJ_ARITH_DOT_HI_B_LOW};
  // Both routings are in-range permutations with FI enabled, so every active
  // lane receives a captured A. Choose its matching B/C in the destination lane.
  const uint64_t routes[] = {0, dpp_modes[1],
                             RJ_ARITH_DPP16 | RJ_ARITH_DPP_FI |
                                 (0x1bULL << RJ_ARITH_DPP_CTRL_SHIFT) | RJ_ARITH_DPP_ROW_MASK |
                                 RJ_ARITH_DPP_BANK_MASK};
  auto cpu_levels = supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : semantics_modes()) {
      if (semantics == RJ_ARITH_SEMANTICS_LOOSE) {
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
          if (instruction_flags & (RJ_ARITH_DPP8 | RJ_ARITH_DPP16)) {
            ASSERT_TRUE(dpp_source(instruction_flags, ~Mask(0), lane, source));
            ASSERT_GE(source, 0);
          }
          auto f = cases[same_halves ? 2 : source % 16];
          input.v[1][lane] = undo_dot2_b(f.b, modifier);
          input.v[2][lane] = f.c ^ (modifier & RJ_ARITH_DOT_NEG_C ? 0x80000000U : 0);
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
          uint64_t flags = cpu | semantics | (scenario % 2 ? RJ_ARITH_FP16_OVFL : 0);
          int error = !Gfx12 && semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                          ? RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                          : RJ_ARITH_SUCCESS;
          if constexpr (Accumulate) {
            if (aliasing_offset < 2 && !error) {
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
                  RJ_ARITH_SUCCESS);
              for (int lane = 0; lane < Lanes; ++lane) {
                want[lane] = separate.v[3][lane];
              }
            }
          }
          uint32_t status = scenario % 2 ? 0xffffff80U : 0x80000055U, old_status = status;
          uint32_t *status_ptr =
              semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS || scenario % 2
                  ? &status
                  : nullptr;
          ASSERT_EQ((invoke_dot<Accumulate, true>(
                        call, flags, exec_mask, instruction_flags,
                        exec_mask ? r.v + aliasing_offset : nullptr, exec_mask ? r.v : nullptr,
                        exec_mask ? r.v + 1 : nullptr, exec_mask ? r.v + 2 : nullptr, status_ptr)),
                    error);
          // The inherited gfx12 DOT2 model leaves EXCP_FLAG_USER unchanged,
          // including invalid products and overflow.
          EXPECT_EQ(status, old_status);
          if (error) {
            r.expect_preserved(input, 0, 0);
            continue;
          }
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
  constexpr uint64_t semantics = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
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
              RJ_ARITH_SUCCESS);
    for (uint64_t cpu : cpus) {
      auto actual = input;
      SCOPED_TRACE(::testing::Message() << scenario << '/' << cpu);
      ASSERT_EQ((invoke_dot<Accumulate, true>(call, cpu | semantics, exec_mask, instruction_flags,
                                              actual.v + aliasing_offset, actual.v, actual.v + 1,
                                              actual.v + 2, &status)),
                RJ_ARITH_SUCCESS);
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
        c &= instruction_flags & RJ_ARITH_DOT_ABS_C ? 0x7fffffffU : ~0U;
        double sum =
            std::bit_cast<float>(c ^ (instruction_flags & RJ_ARITH_DOT_NEG_C ? 0x80000000U : 0));
        for (int term = 0; term < 2; ++term) {
          int sa = term ? (instruction_flags & RJ_ARITH_DOT_HI_A_LOW ? 0 : 16)
                        : (instruction_flags & RJ_ARITH_DOT_LO_A_HIGH ? 16 : 0);
          int sb = term ? (instruction_flags & RJ_ARITH_DOT_HI_B_LOW ? 0 : 16)
                        : (instruction_flags & RJ_ARITH_DOT_LO_B_HIGH ? 16 : 0);
          uint16_t x = uint16_t(a >> sa), y = uint16_t(b >> sb);
          if (instruction_flags & (term ? RJ_ARITH_DOT_NEG_HI_A : RJ_ARITH_DOT_NEG_LO_A)) {
            x ^= 0x8000;
          }
          if (instruction_flags & (term ? RJ_ARITH_DOT_NEG_HI_B : RJ_ARITH_DOT_NEG_LO_B)) {
            y ^= 0x8000;
          }
          sum += double(Bf16 ? bf16_value(x) : f16_value(x)) *
                 double(Bf16 ? bf16_value(y) : f16_value(y));
        }
        expect_f32(actual, float(sum), RJ_ARITH_SEMANTICS_LOOSE, /*atol=*/2e-6, /*rtol=*/2e-7);
      },
      Accumulate ? 0 : dot2_modifiers, true);
  if constexpr (Gfx12) {
    check_exact_dot2<Lanes, Accumulate, Gfx12>(call, Bf16 ? gfx12_bf16_cases : gfx12_f16_cases);
  } else {
    check_exact_dot2<Lanes, Accumulate, Gfx12>(call, Bf16 ? gfx11_bf16_cases : gfx11_f16_cases);
  }
}

// Native BF16 input/accumulator flushing is an intentional Loose policy.
TEST(Dot2F32Bf16W32Gfx12, LooseNativeFlushing) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool tiny_c : {false, true}) {
      Registers<4, 32> r{};
      r.v[0][0] = tiny_c ? 0 : 0x0000007fU;
      r.v[1][0] = tiny_c ? 0 : 0x00007f00U;
      r.v[2][0] = tiny_c ? 1U : 0;
      ASSERT_EQ(rj_arith_v_dot2_f32_bf16_w32_gfx12(cpu | RJ_ARITH_SEMANTICS_LOOSE, ~0U, 0, r.v + 3,
                                                   r.v, r.v + 1, r.v + 2, nullptr),
                RJ_ARITH_SUCCESS);
#if defined(RJ_ARITH_HAVE_X86_64_V4_BF16)
      const bool native = (cpu & RJ_CPU_LEVEL_MASK) >= RJ_CPU_X86_64_ZEN4;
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
                  lanes == 32 ? rj_arith_v_dot2_f32_f16_w32_gfx1030(cpu | semantics, uint32_t(exec),
                                                                    0, &dp, &ap, &bp, &cp, &status)
                              : rj_arith_v_dot2_f32_f16_w64_gfx1030(cpu | semantics, exec, 0, &dp,
                                                                    &ap, &bp, &cp, &status);
              ASSERT_EQ(result, RJ_ARITH_SUCCESS);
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
  check_dot2<32, false, true, false>(rj_arith_v_dot2_f32_f16_w32_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W32Gfx12, Arithmetic) {
  check_dot2<32, true, true, false>(rj_arith_v_dot2_f32_bf16_w32_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W32Gfx11, Arithmetic) {
  check_dot2<32, false, false, false>(rj_arith_v_dot2_f32_f16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W32Gfx11, Arithmetic) {
  check_dot2<32, true, false, false>(rj_arith_v_dot2_f32_bf16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2AccF32F16W32, Arithmetic) {
  check_dot2<32, false, false, true>(rj_arith_v_dot2acc_f32_f16_w32);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W64Gfx12, Arithmetic) {
  check_dot2<64, false, true, false>(rj_arith_v_dot2_f32_f16_w64_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W64Gfx12, Arithmetic) {
  check_dot2<64, true, true, false>(rj_arith_v_dot2_f32_bf16_w64_gfx12);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32F16W64Gfx11, Arithmetic) {
  check_dot2<64, false, false, false>(rj_arith_v_dot2_f32_f16_w64);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2F32Bf16W64Gfx11, Arithmetic) {
  check_dot2<64, true, false, false>(rj_arith_v_dot2_f32_bf16_w64);
}

// Check DOT2 arithmetic, modifiers, aliases, and semantics support.
TEST(Dot2AccF32F16W64, Arithmetic) {
  check_dot2<64, false, false, true>(rj_arith_v_dot2acc_f32_f16_w64);
}

// Check RDNA2 (gfx1030) FP16 DOT2 across scalar/AVX2/AVX-512, Wave32/Wave64, modifiers, DPP,
// aliasing, Loose, mode 2, and mode 3 rejection.
template <int Lanes, typename Call> void check_dot2_gfx1030(Call call) {
  check_dot2_simd<Lanes, false>(call);
  check_loose_dot<Lanes, false, true>(
      call, dot2_inputs<Lanes, false, false>(),
      [](uint32_t actual, uint32_t a, uint32_t b, uint32_t c, uint32_t, uint64_t,
         uint32_t instruction_flags) {
        c &= instruction_flags & RJ_ARITH_DOT_ABS_C ? 0x7fffffffU : ~0U;
        double sum =
            std::bit_cast<float>(c ^ (instruction_flags & RJ_ARITH_DOT_NEG_C ? 0x80000000U : 0));
        for (int term = 0; term < 2; ++term) {
          int sa = term ? (instruction_flags & RJ_ARITH_DOT_HI_A_LOW ? 0 : 16)
                        : (instruction_flags & RJ_ARITH_DOT_LO_A_HIGH ? 16 : 0);
          int sb = term ? (instruction_flags & RJ_ARITH_DOT_HI_B_LOW ? 0 : 16)
                        : (instruction_flags & RJ_ARITH_DOT_LO_B_HIGH ? 16 : 0);
          uint16_t x = uint16_t(a >> sa), y = uint16_t(b >> sb);
          if (instruction_flags & (term ? RJ_ARITH_DOT_NEG_HI_A : RJ_ARITH_DOT_NEG_LO_A)) {
            x ^= 0x8000;
          }
          if (instruction_flags & (term ? RJ_ARITH_DOT_NEG_HI_B : RJ_ARITH_DOT_NEG_LO_B)) {
            y ^= 0x8000;
          }
          sum += double(f16_value(x)) * double(f16_value(y));
        }
        expect_f32(actual, float(sum), RJ_ARITH_SEMANTICS_LOOSE, /*atol=*/2e-6, /*rtol=*/2e-7);
      },
      dot2_modifiers, true);
  check_exact_dot2<Lanes, false, false>(call, gfx1030_f16_cases);
}

TEST(Dot2F32F16W32Gfx1030, Arithmetic) {
  check_dot2_gfx1030<32>(rj_arith_v_dot2_f32_f16_w32_gfx1030);
}

TEST(Dot2F32F16W64Gfx1030, Arithmetic) {
  check_dot2_gfx1030<64>(rj_arith_v_dot2_f32_f16_w64_gfx1030);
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
      for (uint64_t sem : {RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        const uint64_t all_ignored_fp = RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                        RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_ARITH_FP_IEEE_MODE |
                                        RJ_ARITH_FP_ROUND_MASK | RJ_ARITH_FP16_OVFL;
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
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x55U);
        for (int lane = 0; lane < Lanes; ++lane) {
          EXPECT_EQ(r.v[3][lane], expected[lane]) << cpu << '/' << sem << "/lane=" << lane;
        }

        // 2) NEG_LO_A flips sign bit of NaN before widening (v_dot2_f32_f16__neg_lo lane 2904).
        Registers<4, Lanes> neg_r{};
        neg_r.v[0][Lanes - 1] = 0x8b5f7e51U;
        neg_r.v[1][Lanes - 1] = 0x741e07e5U;
        neg_r.v[2][Lanes - 1] = 0x3e955606U;
        ASSERT_EQ(call(flags, Mask(1) << (Lanes - 1), RJ_ARITH_DOT_NEG_LO_A, neg_r.v + 3, neg_r.v,
                       neg_r.v + 1, neg_r.v + 2, &status),
                  RJ_ARITH_SUCCESS);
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
        ASSERT_EQ(call(flags, Mask(0xf), RJ_ARITH_DOT_CLAMP, cl_r.v + 3, cl_r.v, cl_r.v + 1,
                       cl_r.v + 2, &status),
                  RJ_ARITH_SUCCESS);
        EXPECT_EQ(cl_r.v[3][0], 0xbf800000U);
        EXPECT_EQ(cl_r.v[3][1], 0x477fe000U);
        EXPECT_EQ(cl_r.v[3][2], 0x7f800000U);
        EXPECT_EQ(cl_r.v[3][3], 0x7fc00000U);

        // 4) Invalid instruction_flags and mode 3 leave D and trapsts untouched.
        Registers<4, Lanes> err_r{};
        err_r.v[3][0] = 0x12345678U;
        EXPECT_EQ(call(flags, ~Mask(0), 1ULL << 11, err_r.v + 3, err_r.v, err_r.v + 1, err_r.v + 2,
                       &status),
                  RJ_ARITH_ERROR_INVALID_FLAGS);
        EXPECT_EQ(err_r.v[3][0], 0x12345678U);
        EXPECT_EQ(call(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, ~Mask(0), 0,
                       err_r.v + 3, err_r.v, err_r.v + 1, err_r.v + 2, &status),
                  RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        EXPECT_EQ(err_r.v[3][0], 0x12345678U);
        EXPECT_EQ(status, 0x55U);
      }
    }
  };
  run_wave.template operator()<32>(rj_arith_v_dot2_f32_f16_w32_gfx1030);
  run_wave.template operator()<64>(rj_arith_v_dot2_f32_f16_w64_gfx1030);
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
    for (uint64_t semantics :
         {RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (uint64_t instruction_flags : {uint64_t(0), uint64_t(RJ_ARITH_DOT_CLAMP)}) {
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
                  ? rj_arith_v_dot2_f32_f16_w32_gfx1030(flags, ~0u, instruction_flags, &dp, &ap,
                                                        &bp, &cp, &status)
                  : rj_arith_v_dot2_f32_f16_w64_gfx1030(flags, ~UINT64_C(0), instruction_flags, &dp,
                                                        &ap, &bp, &cp, &status);
          ASSERT_EQ(result, RJ_ARITH_SUCCESS);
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
