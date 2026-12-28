// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for sine/cosine inputs, modifiers, and exact/loose result checks.

#include "common/capture_hash.h"
#include "common/contracts.h"
#include "common/cpu.h"
#include "common/dpp_reference.h"
#include "common/floating_point.h"
#include "common/half_reference.h"
#include "common/integer.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "math/older_half_unary_test.h"
#include "math/trig_golden.h"
#include "rj_arith/detail/rj_arith_math.h"
#include <bit>

#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace {
using namespace rocjitsu::arith::test;

// Check sine/cosine arithmetic, modifiers, and FP-status expectations for the supplied entry
// point.
template <int Lanes, bool Half, bool Gfx12, typename Call> void check_trig(Call call, bool cosine) {
  // The inherited rocjitsu digest independently validates the complete half
  // domain. Retain its results as a compact runtime oracle for modifier/DPP
  // checks; never use an unchecked scalar rj-arith call as a numerical reference.
  std::vector<uint16_t> half_table;
  if constexpr (Half) {
    half_table.resize(65536);
    for (auto cpu : supported_cpu_levels()) {
      SCOPED_TRACE(cpu);
      uint64_t hash = capture_hash_seed;
      Registers<2, Lanes> r;
      for (int base = 0; base < 65536; base += Lanes) {
        for (int lane = 0; lane < Lanes; ++lane) {
          r.v[0][lane] = base + lane;
        }
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                           RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                       WaveMask<Lanes>(~WaveMask<Lanes>(0)), 0, r.v[1], r.v[0], nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          half_table[base + lane] = uint16_t(r.v[1][lane]);
          hash = capture_hash_word(hash, half_table[base + lane]);
        }
      }
      ASSERT_EQ(hash, cosine ? 0xc6c3112c531e4391ULL : 0xb6245e65a23f99f9ULL);
    }
  }
  Registers<2, Lanes> random_input;
  std::minstd_rand random;
  for (int reg = 0; reg < 2; ++reg) {
    for (int lane = 0; lane < Lanes; ++lane) {
      random_input.v[reg][lane] =
          Half ? random_word(random)
               : std::bit_cast<uint32_t>(float(int(random() >> 7) - int(1U << 23)) /
                                         float(1U << 23));
    }
  }
  for (auto cpu : supported_cpu_levels()) {
    for (auto semantics : semantics_modes()) {
      for (int scenario = 0; scenario < 40; ++scenario) {
        for (int d : {0, 1}) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << '/' << semantics << '/' << scenario << '/' << d);
          bool exact = semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
          auto input = random_input;
          int golden_count = int(sizeof(trig_golden) / sizeof(trig_golden[0]));
          if constexpr (!Half) {
            if (exact) {
              for (int lane = 0; lane < Lanes; ++lane) {
                input.v[0][lane] = trig_golden[(lane + scenario) % golden_count][0];
              }
            }
          }
          uint64_t mode =
              ((uint64_t(scenario) & 3) << 6) | (scenario & 4 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0);
          if (Half || !exact) {
            mode |= (scenario & 8 ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0) |
                    (scenario & 16 ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0);
          }
          if (Half) {
            mode |= (scenario & 1 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0) |
                    (scenario & 2 ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0);
          }
          if (scenario >= 33) {
            mode |= dpp_modes[scenario - 33];
          }
          auto actual = input;
          auto exec_mask = exec_mask_for_case<Lanes>(scenario);
          uint32_t status = 0x80000000U;
          ASSERT_EQ(call(cpu | semantics, exec_mask, mode, actual.v[d], actual.v[0], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status & 0xffffff80U, 0x80000000U);
          if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
            EXPECT_EQ(status, 0x80000000U);
          }
          for (int lane = 0; lane < Lanes; ++lane) {
            int source = lane;
            bool enabled = mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)
                               ? dpp_source(mode, exec_mask, lane, source)
                               : bool((exec_mask >> lane) & 1);
            if (!enabled) {
              EXPECT_EQ(actual.v[d][lane], input.v[d][lane]);
              continue;
            }
            uint32_t raw = source < 0 ? 0 : input.v[0][source];
            int shift = Half && (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 16 : 0;
            double expected;
            if constexpr (Half) {
              uint16_t h = uint16_t(raw >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
              if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
                h &= 0x7fffU;
              }
              if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
                h ^= 0x8000U;
              }
              expected = half_value(half_table[h]);
            } else if (exact) {
              expected = std::bit_cast<float>(
                  source < 0 ? (cosine ? 0x3f800000U : 0)
                             : trig_golden[(source + scenario) % golden_count][cosine ? 2 : 1]);
            } else {
              double x = std::bit_cast<float>(raw);
              if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
                x = std::abs(x);
              }
              if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
                x = -x;
              }
              double angle = x * 0x1.921fb54442d18p+2;
              expected = cosine ? std::cos(angle) : std::sin(angle);
            }
            int omod = Gfx12 || (!Half && cosine) ? int((mode >> 6) & 3) : 0;
            if (omod) {
              if (std::abs(expected) < (Half ? 0x1p-14 : 0x1p-126)) {
                expected = 0;
              }
              expected = std::ldexp(expected, omod == 3 ? -1 : omod);
              if (std::abs(expected) < (Half ? 0x1p-14 : 0x1p-126)) {
                // The existing SinF16Div2NegativeMinNormal capture preserves this sign.
                expected = Half || !cosine ? std::copysign(0.0, expected) : 0.0;
              }
            }
            if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
              expected = !(expected > 0) ? 0 : expected > 1 ? 1 : expected;
            }
            if constexpr (Half) {
              EXPECT_EQ(actual.v[d][lane] & ~(0xffffU << shift),
                        input.v[d][lane] & ~(0xffffU << shift));
              expected = half_value(half_bits(expected));
              expect_f32(std::bit_cast<uint32_t>(f16_value(uint16_t(actual.v[d][lane] >> shift))),
                         float(expected),
                         exact ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                               : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                         /*atol=*/0.0005f, /*rtol=*/0.0f);
            } else {
              expect_f32(actual.v[d][lane], float(expected),
                         exact ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT
                               : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                         /*atol=*/8e-7f, /*rtol=*/0.0f);
            }
          }
          actual.expect_preserved(input, d, 1);
        }
      }
    }
  }
  auto unchanged = random_input;
  expect_alu_invalid_flags<true>(
      [&](auto flags, auto mode) {
        uint32_t status = 0x80000000U;
        int error = call(flags, WaveMask<Lanes>(~WaveMask<Lanes>(0)), mode, unchanged.v[1],
                         unchanged.v[0], &status);
        unchanged.expect_preserved(random_input, 0, 0);
        EXPECT_EQ(status, 0x80000000U);
        return error;
      },
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
          RJ_INTERNAL_ARITH_ALU_CLAMP |
          (Half ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D : 0));
  // gfx1151 (MODE 0xf0) and gfx1201 give the same causes over every FP16 input
  // and this FP32 sample. Inactive signaling NaNs contribute nothing.
  constexpr uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                             (Gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  uint64_t hash = capture_hash_seed;
  Registers<2, Lanes> r;
  for (int lane = 0; lane < Lanes; ++lane) {
    r.v[0][lane] = Half ? 0x7c01 : 0x7f800001;
  }
  for (int i = 0; i < 65536; ++i) {
    r.v[0][0] = Half ? uint32_t(i) : (uint32_t(i) << 16) | ((uint32_t(i) * 0x9e37U) & 0xffffU);
    uint32_t status = 0xffffff80U;
    ASSERT_EQ(call(flags, WaveMask<Lanes>(1), 0, r.v[1], r.v[0], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    hash = capture_hash_word(hash, status & 127);
  }
  static const uint64_t hashes[] = {0x913b970847c228c5ULL, 0xe20e76a163b6a725ULL,
                                    0xf472e5e37b9f5087ULL, 0x07408432d8c13fa5ULL};
  EXPECT_EQ(hash, hashes[(Half ? 0 : 2) + int(cosine)]);
}
} // namespace

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF32W32Gfx11, Arithmetic) {
  check_trig<32, false, false>(rj_internal_arith_v_sin_f32_w32, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF32W32Gfx11, Arithmetic) {
  check_trig<32, false, false>(rj_internal_arith_v_cos_f32_w32, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF32W32Gfx12, Arithmetic) {
  check_trig<32, false, true>(rj_internal_arith_v_sin_f32_w32_gfx12, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF32W32Gfx12, Arithmetic) {
  check_trig<32, false, true>(rj_internal_arith_v_cos_f32_w32_gfx12, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF16W32Gfx11, Arithmetic) {
  check_trig<32, true, false>(rj_internal_arith_v_sin_f16_w32, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF16W32Gfx11, Arithmetic) {
  check_trig<32, true, false>(rj_internal_arith_v_cos_f16_w32, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF16W32Gfx12, Arithmetic) {
  check_trig<32, true, true>(rj_internal_arith_v_sin_f16_w32_gfx12, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF16W32Gfx12, Arithmetic) {
  check_trig<32, true, true>(rj_internal_arith_v_cos_f16_w32_gfx12, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF32W64Gfx11, Arithmetic) {
  check_trig<64, false, false>(rj_internal_arith_v_sin_f32_w64, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF32W64Gfx11, Arithmetic) {
  check_trig<64, false, false>(rj_internal_arith_v_cos_f32_w64, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF32W64Gfx12, Arithmetic) {
  check_trig<64, false, true>(rj_internal_arith_v_sin_f32_w64_gfx12, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF32W64Gfx12, Arithmetic) {
  check_trig<64, false, true>(rj_internal_arith_v_cos_f32_w64_gfx12, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF16W64Gfx11, Arithmetic) {
  check_trig<64, true, false>(rj_internal_arith_v_sin_f16_w64, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF16W64Gfx11, Arithmetic) {
  check_trig<64, true, false>(rj_internal_arith_v_cos_f16_w64, true);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathSinF16W64Gfx12, Arithmetic) {
  check_trig<64, true, true>(rj_internal_arith_v_sin_f16_w64_gfx12, false);
}

// Check sine/cosine arithmetic, modifiers, and FP-status expectations.
TEST(MathCosF16W64Gfx12, Arithmetic) {
  check_trig<64, true, true>(rj_internal_arith_v_cos_f16_w64_gfx12, true);
}

// gfx1201 replay: SIN div:2 underflows to -0; multiplying tiny results flushes to +0.
TEST(MathSinF32W32Gfx12, OutputDenormalSigns) {
  for (auto cpu : supported_cpu_levels()) {
    {
      Registers<2, 32> r;
      r.v[0][0] = 0x80219d40U;
      r.v[0][1] = 0x80000001U;
      r.v[0][2] = 0x80149d40U; // Normal SIN result becomes subnormal only after div:2.
      uint32_t status = 0;
      const auto flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
      ASSERT_EQ(rj_internal_arith_v_sin_f32_w32_gfx12(flags, 7, RJ_INTERNAL_ARITH_ALU_OMOD_HALF,
                                                      r.v[1], r.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(r.v[1][0], 0x80000000U);
      EXPECT_EQ(r.v[1][2], 0x80000000U);
      for (auto mode : {RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4}) {
        ASSERT_EQ(rj_internal_arith_v_sin_f32_w32_gfx12(flags, 3, mode, r.v[1], r.v[0], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[1][1], 0U);
      }
    }
  }
}

// Smallest positive subnormal at MODE 0xf0. FP32 COS treats the input
// as zero; FP16 COS still reports INPUT_DENORM and INEXACT.
TEST(MathTrigWave64, SubnormalWidthAndModifierCauses) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool gfx12 : {false, true}) {
      for (bool half : {false, true}) {
        for (bool cosine : {false, true}) {
          auto call = half ? (cosine ? (gfx12 ? rj_internal_arith_v_cos_f16_w64_gfx12
                                              : rj_internal_arith_v_cos_f16_w64)
                                     : (gfx12 ? rj_internal_arith_v_sin_f16_w64_gfx12
                                              : rj_internal_arith_v_sin_f16_w64))
                           : (cosine ? (gfx12 ? rj_internal_arith_v_cos_f32_w64_gfx12
                                              : rj_internal_arith_v_cos_f32_w64)
                                     : (gfx12 ? rj_internal_arith_v_sin_f32_w64_gfx12
                                              : rj_internal_arith_v_sin_f32_w64));
          const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
          for (auto mod : {0u, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_CLAMP}) {
            uint32_t data[64]{}, state = 0x80;
            data[0] = half ? 0x7c01u : 0x7f800001u;
            data[63] = half ? 0x0001beefu : 1u;
            const uint32_t *src = data;
            uint32_t *dest = data;
            const uint64_t flags = cpu | policy | (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
            ASSERT_EQ(
                call(flags, UINT64_C(1) << 63,
                     mod | (half ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D : 0),
                     dest, src, &state),
                RJ_INTERNAL_ARITH_SUCCESS);
            const uint32_t cause = cosine ? (half ? 0x22u : 0u) : 0x32u;
            const uint32_t expected =
                !mod ? cause : (gfx12 && mod == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? cause & 2u : 0u);
            EXPECT_EQ(state, 0x80u | expected);
            EXPECT_EQ(data[0], half ? 0x7c01u : 0x7f800001u);
            if (half) {
              EXPECT_EQ(data[63] & 0xffffu, 0xbeefu);
            }
            if (!mod) {
              EXPECT_EQ(half ? data[63] >> 16 : data[63],
                        cosine ? (half ? 0x3c00u : 0x3f800000u) : 6u);
            }
          }
        }
      }
    }
  }
}

// On gfx1010 and gfx1030, SDWA output scaling preserves a signaling
// payload when MODE.IEEE is clear. Test both halves of a wave64 and masked lanes.
TEST(MathTrigGfx10, SdwaSinPreservesSignalingPayloadUnderOmod) {
  for (auto cpu : supported_cpu_levels()) {
    for (auto policy : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      const uint64_t flags = cpu | policy | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                             RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                             RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                             RJ_INTERNAL_ARITH_FP_ROUND_DOWN;
      for (uint64_t ieee : {UINT64_C(0), uint64_t(RJ_INTERNAL_ARITH_FP_IEEE_MODE)}) {
        for (auto scale : {RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                           RJ_INTERNAL_ARITH_ALU_OMOD_HALF}) {
          uint32_t a[64]{0x7f801234u}, d[64]{}, state = 0x55;
          a[63] = 0xff812345u;
          d[1] = 0x12345678u;
          const uint32_t mode = RJ_INTERNAL_ARITH_ALU_SDWA | scale;
          ASSERT_EQ(rj_internal_arith_v_sin_f32_w32_gfx10(flags | ieee, 1, mode, d, a, &state),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(d[0], ieee ? 0x7fc01234u : 0x7f801234u);
          ASSERT_EQ(rj_internal_arith_v_sin_f32_w64_gfx10(flags | ieee, 0x8000000000000001ull, mode,
                                                          d, a, &state),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(d[0], ieee ? 0x7fc01234u : 0x7f801234u);
          EXPECT_EQ(d[1], 0x12345678u);
          EXPECT_EQ(d[63], ieee ? 0xffc12345u : 0xff812345u);
          EXPECT_EQ(state, 0x55u);
        }
      }
    }
  }
}

// Selected half operands, aliases and qualification follow the inherited trig mapping.
TEST(MathOlderHalfTrig, Arithmetic) {
  rocjitsu::arith::test::check_older_half_unary<32>(rj_internal_arith_v_sin_f16_w32_gfx908, 10);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_internal_arith_v_sin_f16_w64_gfx908, 10);
  rocjitsu::arith::test::check_older_half_unary<32>(rj_internal_arith_v_cos_f16_w32_gfx908, 11);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_internal_arith_v_cos_f16_w64_gfx908, 11);
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (bool cosine : {false, true}) {
      uint32_t data[32];
      for (int lane = 0; lane < 32; ++lane) {
        data[lane] = uint32_t(cosine ? 0x3251 : 0x2abc) | (lane & 1 ? 0x8000 : 0);
      }
      const uint32_t *a = data;
      uint32_t *d = data;
      uint32_t status = 0;
      auto call =
          cosine ? rj_internal_arith_v_cos_f16_w32_gfx908 : rj_internal_arith_v_sin_f16_w32_gfx908;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, UINT32_MAX, 0, d, a,
                     &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(data[lane], 0x3531U | (!cosine && (lane & 1) ? 0x8000U : 0U));
      }
    }
  }
}

TEST(MathTrigF32, SimdMatchesScalarAtIntervalBoundaries) {
  using namespace rocjitsu::arith::test;
  const auto levels = supported_cpu_levels();
  // Around each power of two, sample both neighboring floats and both signs.
  // Fraction samples also straddle each lookup-table interval.
  for (auto call : {rj_internal_arith_v_sin_f32_w32_gfx12, rj_internal_arith_v_cos_f32_w32_gfx12}) {
    for (unsigned exponent = 1; exponent < 255; ++exponent) {
      for (unsigned bin = 0; bin < 64; bin += 4) {
        Registers<3, 32> r{};
        for (unsigned lane = 0; lane < 32; ++lane) {
          const uint32_t center = (exponent << 23) + ((bin + lane / 8) << 17);
          const uint32_t offsets[] = {UINT32_MAX, 0, 1, 0xffff};
          r.v[0][lane] = (center + offsets[lane % 4]) | ((lane & 4) ? 0x80000000u : 0);
        }
        constexpr uint64_t flags =
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | RJ_INTERNAL_ARITH_FP_IEEE_MODE;
        ASSERT_EQ(call(flags, ~0u, 0, r.v[1], r.v[0], nullptr), RJ_INTERNAL_ARITH_SUCCESS);
        for (auto cpu : levels) {
          ASSERT_EQ(call(flags | cpu, ~0u, 0, r.v[2], r.v[0], nullptr), RJ_INTERNAL_ARITH_SUCCESS);
          for (unsigned i = 0; i < 32; ++i) {
            ASSERT_EQ(r.v[2][i], r.v[1][i]) << std::hex << r.v[0][i];
          }
        }
      }
    }
  }
}
