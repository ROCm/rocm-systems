// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// BF16 conversion contracts, seeded rounding, selectors, aliases and inactive lanes.
#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include <gtest/gtest.h>
#include <stdint.h>
#include <tuple>

namespace {
using namespace rocjitsu::arith::test;

// Quantize the discarded low word independently of the production packed addition.
// Special encodings and the SR subnormal convention are inherited from util/data_types.h.
uint32_t narrow_reference(uint32_t raw, uint32_t seed, bool sr, bool saturate, bool gfx950 = false,
                          bool flush_in = false) {
  if (gfx950 && flush_in && (raw & 0x7f800000U) == 0) {
    raw &= 0x80000000U;
  }
  uint32_t top = raw >> 16, tail = raw & 0xffff, magnitude = raw & 0x7fffffff;
  if (magnitude >= 0x7f800000) {
    if (gfx950) {
      if (magnitude > 0x7f800000) {
        return top | 0x0040U;
      }
      return sr && saturate ? (top & 0x8000U) | 0x7f7fU : top;
    }
    if (sr && magnitude > 0x7f800000) {
      return top | 0x7fff;
    }
    return top | (!sr && tail ? 1U : 0U);
  }
  if (sr) {
    if (!magnitude) {
      return top;
    }
    top += tail + (seed >> 16) >= 0x10000;
  } else {
    top += tail > 0x8000 || (tail == 0x8000 && (top & 1));
  }
  return saturate && (top & 0x7fff) == 0x7f80 ? (top & 0x8000) | 0x7f7f : top;
}

uint32_t widen_gfx950_reference(uint32_t raw, uint64_t flags, uint32_t mode) {
  uint32_t effective = conversion_effective_mode(flags, mode, false);
  uint32_t x = (raw >> (effective & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
  if (effective & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    x &= 0x7fffffffU;
  }
  if (effective & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    x ^= 0x80000000U;
  }
  uint32_t mag = x & 0x7fffffffU;
  if (mag > 0x7f800000U) {
    if ((effective & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
        !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
      return 0U;
    }
    return x | 0x00400000U;
  }
  unsigned omod = (effective >> 6) & 3U;
  if (omod && mag < 0x7f800000U) {
    unsigned exp = mag >> 23;
    if (exp == 0) {
      x = 0U;
    } else if (omod == 3) {
      x = exp == 1 ? (x & 0x80000000U) : (x - 0x00800000U);
    } else if (exp + omod >= 255) {
      unsigned rnd = unsigned((flags >> 24) & 3U);
      bool inf = rnd == 0 || rnd == ((x >> 31) ? 2U : 1U);
      x = (x & 0x80000000U) | (inf ? 0x7f800000U : 0x7f7fffffU);
    } else {
      x += omod << 23;
    }
  }
  if (effective & RJ_INTERNAL_ARITH_ALU_CLAMP) {
    if ((x & 0x80000000U) || (x & 0x7fffffffU) == 0) {
      x = 0U;
    } else if ((x & 0x7fffffffU) > 0x3f800000U) {
      x = 0x3f800000U;
    }
  }
  if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && (x & 0x7f800000U) == 0) {
    x &= 0x80000000U;
  }
  return x;
}

// Exercise one BF16 instruction using shared deterministic operands.
template <int Lanes, int Op, bool Gfx950 = false, typename Call> void check(Call call) {
  auto input = conversion_inputs<Lanes>(32);
  const uint32_t edges[] = {0x00000001U, 0x80000001U, 0x007fffffU, 0x807fffffU,
                            0x3f808000U, 0x3f818000U, 0x7f7fffffU, 0xff7fffffU,
                            0x7f800001U, 0x7fc01234U, 0xff800001U, 0x7f800000U,
                            0xff800000U, 0x80000000U, 0,           0x3f807fffU};
  for (int lane = 0; lane < 16; ++lane) {
    input.v[0][lane] = edges[lane];
  }
  if constexpr (Op == 2 || Op == 3) {
    for (int lane = 0; lane < Lanes; ++lane) {
      constexpr uint32_t seeds[] = {0, ~0U, 0x00001000U, 0x80000000U};
      input.v[Op == 2 ? 2 : 4][lane] = seeds[lane % 4];
    }
  }
  uint64_t mode = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                  RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_A |
                  RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
                  RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK |
                  (Op == 0   ? RJ_INTERNAL_ARITH_ALU_HIGH_A
                   : Op == 2 ? RJ_INTERNAL_ARITH_ALU_HIGH_D
                             : 0);
  uint64_t guest_flags =
      Gfx950 ? (Op == 0 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                              RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
                              RJ_INTERNAL_ARITH_FP_ROUND_MASK
                        : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)
             : 0;
  check_conversion<Lanes,
                   Op == 0   ? 1
                   : Op == 3 ? 3
                             : 2,
                   1, 1, true>(
      call, input,
      [](uint64_t a, uint32_t b, uint32_t c, uint32_t old, uint64_t flags, uint32_t mode) {
        if constexpr (Op == 0) {
          if constexpr (Gfx950) {
            return widen_gfx950_reference(uint32_t(a), flags, mode);
          }
          return uint32_t(a >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
        }
        if constexpr (Op == 1 || Op == 2) {
          if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
            a &= 0x7fffffffU;
          }
          if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
            a ^= 0x80000000U;
          }
          if constexpr (Op == 1) {
            if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
              b &= 0x7fffffffU;
            }
            if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
              b ^= 0x80000000U;
            }
          }
        }
        bool saturate = flags & RJ_INTERNAL_ARITH_FP16_OVFL;
        bool flush_in = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
        if constexpr (Op == 2) {
          int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
          return (old & ~(0xffffU << shift)) |
                 (narrow_reference(uint32_t(a), b, true, saturate, Gfx950, flush_in) << shift);
        }
        return narrow_reference(uint32_t(a), Op == 3 ? c << 16 : 0, Op == 3, saturate, Gfx950,
                                flush_in) |
               (narrow_reference(b, Op == 3 ? c & 0xffff0000U : 0, Op == 3, saturate, Gfx950,
                                 flush_in)
                << 16);
      },
      conversion_bits, mode, Gfx950 || Op == 2, guest_flags,
      Op == 0 ? RJ_INTERNAL_ARITH_CVT_SDWA : 0, !Gfx950 || Op == 0);
}
} // namespace

TEST(ConversionBf16WidenW32, Arithmetic) { check<32, 0>(rj_internal_arith_v_cvt_f32_bf16_w32); }

TEST(ConversionBf16WidenW64, Arithmetic) { check<64, 0>(rj_internal_arith_v_cvt_f32_bf16_w64); }

TEST(ConversionBf16PackW32, Arithmetic) { check<32, 1>(rj_internal_arith_v_cvt_pk_bf16_f32_w32); }

TEST(ConversionBf16PackW64, Arithmetic) { check<64, 1>(rj_internal_arith_v_cvt_pk_bf16_f32_w64); }

TEST(ConversionBf16StochasticPackW32, Arithmetic) {
  check<32, 3>(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32);
}

TEST(ConversionBf16StochasticPackW64, Arithmetic) {
  check<64, 3>(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64);
}

// The unsuffixed widening, packed RNE and packed SR entries keep the inherited NaN rules, so both
// strict modes reject them without writing D; Loose and best effort keep the inherited results.
// MI455X returns 0x7fc10000, 0x7fc0 and 0x7fc0 for these inputs (the _gfx950/_gfx1250 models).
TEST(ConversionBf16Unsuffixed, StrictModesRejectInheritedNanRules) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      const bool strict = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      const int expected_error =
          strict ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS : RJ_INTERNAL_ARITH_SUCCESS;
      const uint64_t flags = cpu | semantics;
      SCOPED_TRACE(::testing::Message() << "cpu=" << cpu << " semantics=" << semantics);
      Registers<4, 64> w32{}, w64{};
      auto reset = [&](uint32_t a, uint32_t b) {
        for (int lane = 0; lane < 64; ++lane) {
          for (auto *r : {&w32, &w64}) {
            r->v[0][lane] = 0xdeadbeefU;
            r->v[1][lane] = a;
            r->v[2][lane] = b;
            r->v[3][lane] = 0;
          }
        }
      };
      auto expect = [&](uint32_t want) {
        for (int lane = 0; lane < 64; ++lane) {
          const uint32_t value = strict ? 0xdeadbeefU : want;
          if (lane < 32) {
            EXPECT_EQ(w32.v[0][lane], value) << "w32 lane " << lane;
          }
          EXPECT_EQ(w64.v[0][lane], value) << "w64 lane " << lane;
        }
      };
      reset(0x7f81U, 0);
      EXPECT_EQ(rj_internal_arith_v_cvt_f32_bf16_w32(flags, ~0U, 0, w32.v[0], w32.v[1]),
                expected_error);
      EXPECT_EQ(rj_internal_arith_v_cvt_f32_bf16_w64(flags, ~0ULL, 0, w64.v[0], w64.v[1]),
                expected_error);
      expect(0x7f810000U);
      reset(0x7f800001U, 0);
      EXPECT_EQ(
          rj_internal_arith_v_cvt_pk_bf16_f32_w32(flags, ~0U, 0, w32.v[0], w32.v[1], w32.v[2]),
          expected_error);
      EXPECT_EQ(
          rj_internal_arith_v_cvt_pk_bf16_f32_w64(flags, ~0ULL, 0, w64.v[0], w64.v[1], w64.v[2]),
          expected_error);
      expect(0x7f81U);
      reset(0x7f800002U, 0);
      EXPECT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32(flags, ~0U, 0, w32.v[0], w32.v[1],
                                                           w32.v[2], w32.v[3]),
                expected_error);
      EXPECT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64(flags, ~0ULL, 0, w64.v[0], w64.v[1],
                                                           w64.v[2], w64.v[3]),
                expected_error);
      expect(0x7fffU);
    }
  }
}

// SDWA retains its inherited tiny-input normalization; it is not newly hardware-qualified.
TEST(ConversionBf16WidenW64, SdwaOutput) {
  const uint32_t input[] = {0x007fU, 0x807fU, 0x7f81U, 0xff81U, 0x8000U, 0x0080U, 0x7f7fU, 0xff7fU};
  const uint32_t expected[] = {0x00fe0000U, 0x80fe0000U, 0x7fc10000U, 0xffc10000U,
                               0,           0x01000000U, 0x7f800000U, 0xff800000U};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      Registers<2, 64> values{};
      for (int lane = 0; lane < 64; ++lane) {
        values.v[0][lane] = input[lane % 8];
        values.v[1][lane] = 0xdeadbeefU;
      }
      const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
      const uint64_t mode = RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_2;
      const int error =
          rj_internal_arith_v_cvt_f32_bf16_w64(flags, ~0ULL, mode, values.v[1], values.v[0]);
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        EXPECT_EQ(error, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(rj_internal_arith_v_cvt_f32_bf16_w64(flags, 0, mode, nullptr, nullptr), error);
      } else {
        EXPECT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
      }
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(values.v[1][lane], error ? 0xdeadbeefU : expected[lane % 8]);
      }
    }
  }
}

TEST(ConversionBf16WidenW32Gfx950, Arithmetic) {
  check<32, 0, true>(rj_internal_arith_v_cvt_f32_bf16_w32_gfx950);
}

TEST(ConversionBf16WidenW64Gfx950, Arithmetic) {
  check<64, 0, true>(rj_internal_arith_v_cvt_f32_bf16_w64_gfx950);
}

TEST(ConversionBf16PackW32Gfx950, Arithmetic) {
  check<32, 1, true>(rj_internal_arith_v_cvt_pk_bf16_f32_w32_gfx950);
}

TEST(ConversionBf16PackW64Gfx950, Arithmetic) {
  check<64, 1, true>(rj_internal_arith_v_cvt_pk_bf16_f32_w64_gfx950);
}

// v_cvt_sr_bf16_f32 exists only on gfx950, so its MI350X model is the unsuffixed entry.
TEST(ConversionBf16StochasticW32, Arithmetic) {
  check<32, 2, true>(rj_internal_arith_v_cvt_sr_bf16_f32_w32);
}

TEST(ConversionBf16StochasticW64, Arithmetic) {
  check<64, 2, true>(rj_internal_arith_v_cvt_sr_bf16_f32_w64);
}

// MI350X witnesses (mi355x FP-status captures, `v_cvt_sr_bf16_f32 v230, v220, v221`, MODE 0x2f0
// and 0x8002f0), each {A, seed, old D, FP16_OVFL, D}. sNaNs are quieted keeping the upper payload
// (rows 4 and 5: 0x7fc0 / 0xffc0, not the inherited 0x7fff / 0xffff), and FP16_OVFL saturates +Inf
// to 0x7f7f (row 15).
TEST(ConversionBf16Stochastic, Mi350xWitnesses) {
  const struct {
    uint32_t a, seed, d;
    bool ovfl;
    uint32_t expected;
  } rows[] = {
      {0x7f800001U, 0x3f800000U, 0, false, 0x00007fc0U},
      {0xff800005U, 0x3f800000U, 0, true, 0x0000ffc0U},
      {0x7f800000U, 0x7f800000U, 0xff800000U, false, 0xff807f80U},
      {0x7f800000U, 0x7f800000U, 0xff800000U, true, 0xff807f7fU},
  };
  for (const auto &row : rows) {
    const uint64_t flags = row.ovfl ? RJ_INTERNAL_ARITH_FP16_OVFL : 0;
    // The entry takes no IEEE control, so the lane helper is called without it.
    expect_captured_conversion_lane<2, 1>(rj_internal_arith_v_cvt_sr_bf16_f32_w32, flags, 0, row.a,
                                          row.seed, 0, row.d, row.expected);
  }
}

// MI350X Wave 4B captures (w4b_kuhar_sdwa_dpp_legacy.bin, 81,920 lanes across all 10 MODE presets
// including MODE=0x000 and 0x0ff) establish that gfx950 v_cvt_f32_bf16_sdwa ignores OMOD across
// all guest MODEs, honors source modifiers, output denormal flushing, sNaN quieting, and
// CLAMP to [0, 1] (with MODE.DX10_CLAMP NaN handling), and raises no architectural TRAPSTS
// (qualifying bit_exact_strict_with_fp_status).
TEST(ConversionBf16WidenGfx950, SdwaOutputIgnoresOmodAndAcceptsFpStatus) {
  const uint32_t input[] = {0x007fU, 0x807fU, 0x7f81U, 0xff81U, 0x8000U, 0x0080U, 0x7f7fU, 0xff7fU};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (uint64_t policy :
           {uint64_t{0},
            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
            RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
            RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
        for (uint64_t omod : {uint64_t{0}, uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
                              uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
          for (bool clamped : {false, true}) {
            Registers<2, 64> w32_vals{}, w64_vals{};
            for (int lane = 0; lane < 64; ++lane) {
              const uint32_t packed = input[lane % 8] | ((input[(lane + 3) % 8]) << 16);
              w32_vals.v[0][lane] = packed;
              w32_vals.v[1][lane] = 0xdeadbeefU;
              w64_vals.v[0][lane] = packed;
              w64_vals.v[1][lane] = 0xdeadbeefU;
            }
            const uint64_t flags = cpu | semantics | policy;
            const uint64_t mode = RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_HIGH_A | omod |
                                  (clamped ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0U);
            ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w32_gfx950(flags, 0x800000ffU, mode,
                                                                  w32_vals.v[1], w32_vals.v[0]),
                      RJ_INTERNAL_ARITH_SUCCESS);
            ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w64_gfx950(
                          flags, 0x80000003000000ffULL, mode, w64_vals.v[1], w64_vals.v[0]),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < 64; ++lane) {
              const uint32_t expected = widen_gfx950_reference(
                  w64_vals.v[0][lane], flags,
                  uint32_t(mode & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK)));
              if (lane < 32) {
                EXPECT_EQ(w32_vals.v[1][lane],
                          ((0x800000ffU >> lane) & 1U) ? expected : 0xdeadbeefU);
              }
              EXPECT_EQ(w64_vals.v[1][lane],
                        ((0x80000003000000ffULL >> lane) & 1ULL) ? expected : 0xdeadbeefU);
            }
          }
        }
      }

      // Direct C API coverage of source sign modifiers (ABS_A / NEG_A) combined with CVT_SDWA and
      // active OMOD (IEEE off, output denormal flushing on), independent of bridge staging.
      const uint64_t active_omod_flags = cpu | semantics |
                                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                         RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
      for (auto [src_mod, expected_inf, expected_two] : {
               std::tuple{uint64_t(RJ_INTERNAL_ARITH_ALU_ABS_A), 0x7f800000U, 0x40000000U},
               std::tuple{uint64_t(RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A),
                          0xff800000U, 0xc0000000U},
           }) {
        Registers<2, 64> w32_src{}, w64_src{};
        w32_src.v[0][0] = 0xff803f80U;
        w32_src.v[0][1] = 0xc0003f80U;
        w64_src.v[0][0] = 0xff803f80U;
        w64_src.v[0][63] = 0xc0003f80U;
        const uint64_t mode = RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_HIGH_A |
                              RJ_INTERNAL_ARITH_ALU_OMOD_2 | src_mod;
        ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w32_gfx950(active_omod_flags, 0x3U, mode,
                                                              w32_src.v[1], w32_src.v[0]),
                  RJ_INTERNAL_ARITH_SUCCESS);
        ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w64_gfx950(
                      active_omod_flags, 1ULL | (1ULL << 63), mode, w64_src.v[1], w64_src.v[0]),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(w32_src.v[1][0], expected_inf);
        EXPECT_EQ(w32_src.v[1][1], expected_two);
        EXPECT_EQ(w64_src.v[1][0], expected_inf);
        EXPECT_EQ(w64_src.v[1][63], expected_two);
      }
    }
  }
}

// MI350X witness (mi355x FP-status captures, `v_cvt_f32_bf16 v230, v220`, rows 14 and 15): BF16
// subnormals 0x0001 / 0x8001 widen to 0x00010000 / 0x80010000 unless FP32 output denormals are
// flushed. MODE 0x2a0 (flush input, allow output) and 0x2f0 / 0x230 keep them; MODE 0x250 (allow
// input, flush output) and 0x200 / 0x2c0 return signed zero.
TEST(ConversionBf16WidenGfx950, SubnormalInputFlushOnlyFollowsOutputControl) {
  const uint32_t input[] = {0x0001U, 0x8001U};
  const struct {
    uint64_t policy;
    uint32_t expected[2];
  } cases[] = {
      {0, {0x00010000U, 0x80010000U}},
      {RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, {0x00010000U, 0x80010000U}},
      {RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, {0, 0x80000000U}},
      {RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
       {0, 0x80000000U}},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (const auto &c : cases) {
        SCOPED_TRACE(::testing::Message()
                     << "cpu=" << cpu << " semantics=" << semantics << " policy=" << c.policy);
        Registers<2, 64> w32_vals{}, w64_vals{};
        for (int lane = 0; lane < 64; ++lane) {
          w32_vals.v[0][lane] = input[lane % 2];
          w64_vals.v[0][lane] = input[lane % 2];
        }
        const uint64_t flags = cpu | semantics | c.policy;
        ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w32_gfx950(flags, ~0U, 0, w32_vals.v[1],
                                                              w32_vals.v[0]),
                  RJ_INTERNAL_ARITH_SUCCESS);
        ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf16_w64_gfx950(flags, ~0ULL, 0, w64_vals.v[1],
                                                              w64_vals.v[0]),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          if (lane < 32) {
            EXPECT_EQ(w32_vals.v[1][lane], c.expected[lane % 2]) << "w32 lane " << lane;
          }
          EXPECT_EQ(w64_vals.v[1][lane], c.expected[lane % 2]) << "w64 lane " << lane;
        }
      }
    }
  }
}

// MI455X (gfx1250) v_cvt_sr_pk_bf16_f32 witnesses from the gpu0 and corpus_8192 captures, each
// {A, B, C seeds, MODE-derived flags, D}. NaNs keep their upper payload bits and are quieted
// (0x7f800002 -> 0x7fc0, not the inherited 0x7fff); FP32 input denormals flush only when MODE
// clears the FP32 input-denormal bit (gpu0 row 21: kept at MODE 0x050 and 0x0f0, flushed at 0x0a0
// and 0x000); FP16_OVFL (MODE 0x8000f0) saturates the finite 0x7f7fffff + 0x8000 addend to 0x7f7f
// but keeps +-Inf.
TEST(ConversionBf16StochasticPackGfx1250, Mi455xWitnesses) {
  const struct {
    uint32_t a, b, c;
    uint64_t policy;
    uint32_t expected;
  } cases[] = {
      {0x7fc00001U, 0x7f800002U, 0, 0, 0x7fc07fc0U},
      {0x007fffffU, 0x007fffffU, 0, 0, 0x007f007fU},
      {0x007fffffU, 0x007fffffU, 0, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS, 0},
      {0, 0x7f7fffffU, 0x80000000U, 0, 0x7f800000U},
      {0, 0x7f7fffffU, 0x80000000U, RJ_INTERNAL_ARITH_FP16_OVFL, 0x7f7f0000U},
      {0x7f800000U, 0xff800000U, 0, RJ_INTERNAL_ARITH_FP16_OVFL, 0xff807f80U},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (const auto &c : cases) {
        SCOPED_TRACE(::testing::Message() << "cpu=" << cpu << " semantics=" << semantics
                                          << " a=" << std::hex << c.a << " b=" << c.b);
        Registers<4, 64> w32{}, w64{};
        for (int lane = 0; lane < 64; ++lane) {
          for (auto *r : {&w32, &w64}) {
            r->v[1][lane] = c.a;
            r->v[2][lane] = c.b;
            r->v[3][lane] = c.c;
          }
        }
        const uint64_t flags = cpu | semantics | c.policy;
        const int expected_status =
            semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                : RJ_INTERNAL_ARITH_SUCCESS;
        ASSERT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(flags, ~0U, 0, w32.v[0],
                                                                     w32.v[1], w32.v[2], w32.v[3]),
                  expected_status);
        ASSERT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(flags, ~0ULL, 0, w64.v[0],
                                                                     w64.v[1], w64.v[2], w64.v[3]),
                  expected_status);
        if (expected_status != RJ_INTERNAL_ARITH_SUCCESS) {
          continue;
        }
        for (int lane = 0; lane < 64; ++lane) {
          if (lane < 32) {
            EXPECT_EQ(w32.v[0][lane], c.expected) << "w32 lane " << lane;
          }
          EXPECT_EQ(w64.v[0][lane], c.expected) << "w64 lane " << lane;
        }
      }
    }
  }
}

// The gfx1250 packed SR entry takes only FLUSH_INPUT_DENORMALS among guest FP controls, keeps
// inactive lanes, and reads C before writing an aliased destination.
TEST(ConversionBf16StochasticPackGfx1250, ControlsMaskAndAlias) {
  Registers<3, 64> regs{};
  for (int lane = 0; lane < 64; ++lane) {
    regs.v[0][lane] = 0x3f800001U;
    regs.v[1][lane] = 0x40000001U;
    regs.v[2][lane] = 0xffffffffU;
  }
  const uint64_t strict = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  EXPECT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(
                strict | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, ~0U, 0, regs.v[2], regs.v[0],
                regs.v[1], regs.v[2]),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  // D aliases C; lane 1 is inactive. Each 0xffff addend carries the one-ULP tail into BF16 bit 0.
  ASSERT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(strict, ~2ULL, 0, regs.v[2],
                                                               regs.v[0], regs.v[1], regs.v[2]),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(regs.v[2][0], 0x40013f81U);
  EXPECT_EQ(regs.v[2][1], 0xffffffffU);
  EXPECT_EQ(regs.v[2][63], 0x40013f81U);
}

// No MI455X capture sets ABS/NEG on A or B, so both strict modes refuse them without writing D;
// loose and best effort keep ignoring them, and ABS/NEG on the seed C stays accepted.
TEST(ConversionBf16StochasticPackGfx1250, StrictModesRefuseSourceSigns) {
  constexpr uint64_t abs_a = RJ_INTERNAL_ARITH_ALU_ABS_A, abs_b = RJ_INTERNAL_ARITH_ALU_ABS_B,
                     neg_a = RJ_INTERNAL_ARITH_ALU_NEG_A, neg_b = RJ_INTERNAL_ARITH_ALU_NEG_B;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      const bool strict = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                          semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      for (uint64_t mode : {neg_a | abs_b, abs_a, neg_a, abs_b, neg_b}) {
        SCOPED_TRACE(::testing::Message()
                     << "cpu=" << cpu << " semantics=" << semantics << " mode=" << mode);
        Registers<4, 64> w32{}, w64{};
        for (int lane = 0; lane < 64; ++lane) {
          for (auto *r : {&w32, &w64}) {
            r->v[0][lane] = 0xdeadbeefU;
            r->v[1][lane] = 0x3f800000U;
            r->v[2][lane] = 0xc0000000U;
            r->v[3][lane] = 1;
          }
        }
        const int expected_error =
            strict ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS : RJ_INTERNAL_ARITH_SUCCESS;
        EXPECT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(
                      cpu | semantics, ~0U, mode, w32.v[0], w32.v[1], w32.v[2], w32.v[3]),
                  expected_error);
        EXPECT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(
                      cpu | semantics, ~0ULL, mode, w64.v[0], w64.v[1], w64.v[2], w64.v[3]),
                  expected_error);
        const uint32_t expected = strict ? 0xdeadbeefU : 0xc0003f80U;
        for (int lane = 0; lane < 64; ++lane) {
          if (lane < 32) {
            EXPECT_EQ(w32.v[0][lane], expected) << "w32 lane " << lane;
          }
          EXPECT_EQ(w64.v[0][lane], expected) << "w64 lane " << lane;
        }
      }
    }
    Registers<4, 32> seed{};
    for (int lane = 0; lane < 32; ++lane) {
      seed.v[1][lane] = 0x3f800000U;
      seed.v[2][lane] = 0xc0000000U;
      seed.v[3][lane] = 1;
    }
    ASSERT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w32_gfx1250(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, ~0U,
                  RJ_INTERNAL_ARITH_ALU_ABS_C | RJ_INTERNAL_ARITH_ALU_NEG_C, seed.v[0], seed.v[1],
                  seed.v[2], seed.v[3]),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(seed.v[0][0], 0xc0003f80U);
    EXPECT_EQ(seed.v[0][31], 0xc0003f80U);
  }
}

// Every CPU level agrees with the per-half reference on special, subnormal and random operands
// under each FLUSH_INPUT_DENORMALS / FP16_OVFL combination.
TEST(ConversionBf16StochasticPackGfx1250, CpuLevelsMatchReference) {
  const uint32_t edges[] = {0x00000001U, 0x80000001U, 0x007fffffU, 0x807fffffU,
                            0x3f808000U, 0x7f7fffffU, 0xff7fffffU, 0x7f800001U,
                            0x7fc01234U, 0xff800001U, 0x7f800000U, 0xff800000U,
                            0x80000000U, 0,           0x3f807fffU, 0xffffffffU};
  Registers<4, 64> input{};
  uint32_t state = 0x12345678U;
  for (int lane = 0; lane < 64; ++lane) {
    state = state * 1664525U + 1013904223U;
    input.v[1][lane] = lane < 16 ? edges[lane] : state;
    state = state * 1664525U + 1013904223U;
    input.v[2][lane] = lane < 16 ? edges[15 - lane] : state;
    state = state * 1664525U + 1013904223U;
    input.v[3][lane] = state;
  }
  auto reference = [](uint32_t raw, uint32_t seed, bool saturate, bool flush_in) {
    if (saturate && (raw & 0x7fffffffU) == 0x7f800000U) {
      return raw >> 16;
    }
    return narrow_reference(raw, seed, true, saturate, true, flush_in);
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t policy :
         {uint64_t{0}, uint64_t(RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS),
          uint64_t(RJ_INTERNAL_ARITH_FP16_OVFL),
          uint64_t(RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP16_OVFL)}) {
      SCOPED_TRACE(::testing::Message() << "cpu=" << cpu << " policy=" << policy);
      auto regs = input;
      ASSERT_EQ(rj_internal_arith_v_cvt_sr_pk_bf16_f32_w64_gfx1250(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | policy, ~0ULL, 0,
                    regs.v[0], regs.v[1], regs.v[2], regs.v[3]),
                RJ_INTERNAL_ARITH_SUCCESS);
      const bool saturate = policy & RJ_INTERNAL_ARITH_FP16_OVFL;
      const bool flush_in = policy & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
      for (int lane = 0; lane < 64; ++lane) {
        const uint32_t seeds = input.v[3][lane];
        const uint32_t expected =
            reference(input.v[1][lane], seeds << 16, saturate, flush_in) |
            (reference(input.v[2][lane], seeds & 0xffff0000U, saturate, flush_in) << 16);
        EXPECT_EQ(regs.v[0][lane], expected) << "lane " << lane;
      }
    }
  }
}
