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
  uint32_t x = (raw >> (effective & RJ_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
  if (effective & RJ_ARITH_ALU_ABS_A) {
    x &= 0x7fffffffU;
  }
  if (effective & RJ_ARITH_ALU_NEG_A) {
    x ^= 0x80000000U;
  }
  uint32_t mag = x & 0x7fffffffU;
  if (mag > 0x7f800000U) {
    if ((effective & RJ_ARITH_ALU_CLAMP) && !(flags & RJ_ARITH_FP_DX10_CLAMP_OFF)) {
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
  if (effective & RJ_ARITH_ALU_CLAMP) {
    if ((x & 0x80000000U) || (x & 0x7fffffffU) == 0) {
      x = 0U;
    } else if ((x & 0x7fffffffU) > 0x3f800000U) {
      x = 0x3f800000U;
    }
  }
  if ((flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && (x & 0x7f800000U) == 0) {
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
  uint64_t mode = RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_ABS_C |
                  RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_NEG_C |
                  RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK |
                  (Op == 0   ? RJ_ARITH_ALU_HIGH_A
                   : Op == 2 ? RJ_ARITH_ALU_HIGH_D
                             : 0);
  uint64_t guest_flags =
      Gfx950 ? (Op == 0 ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                              RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_DX10_CLAMP_OFF |
                              RJ_ARITH_FP_ROUND_MASK
                        : RJ_ARITH_FP_FLUSH_INPUT_DENORMALS)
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
          return uint32_t(a >> (mode & RJ_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
        }
        if constexpr (Op == 1 || Op == 2) {
          if (mode & RJ_ARITH_ALU_ABS_A) {
            a &= 0x7fffffffU;
          }
          if (mode & RJ_ARITH_ALU_NEG_A) {
            a ^= 0x80000000U;
          }
          if constexpr (Op == 1) {
            if (mode & RJ_ARITH_ALU_ABS_B) {
              b &= 0x7fffffffU;
            }
            if (mode & RJ_ARITH_ALU_NEG_B) {
              b ^= 0x80000000U;
            }
          }
        }
        bool saturate = flags & RJ_ARITH_FP16_OVFL;
        bool flush_in = flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
        if constexpr (Op == 2) {
          int shift = mode & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
          return (old & ~(0xffffU << shift)) |
                 (narrow_reference(uint32_t(a), b, true, saturate, Gfx950, flush_in) << shift);
        }
        return narrow_reference(uint32_t(a), Op == 3 ? c << 16 : 0, Op == 3, saturate, Gfx950,
                                flush_in) |
               (narrow_reference(b, Op == 3 ? c & 0xffff0000U : 0, Op == 3, saturate, Gfx950,
                                 flush_in)
                << 16);
      },
      conversion_bits, mode, true, guest_flags, Op == 0 ? RJ_ARITH_CVT_SDWA : 0,
      !Gfx950 || Op == 0);
}
} // namespace

TEST(ConversionBf16WidenW32, Arithmetic) { check<32, 0>(rj_arith_v_cvt_f32_bf16_w32); }

TEST(ConversionBf16WidenW64, Arithmetic) { check<64, 0>(rj_arith_v_cvt_f32_bf16_w64); }

TEST(ConversionBf16PackW32, Arithmetic) { check<32, 1>(rj_arith_v_cvt_pk_bf16_f32_w32); }

TEST(ConversionBf16PackW64, Arithmetic) { check<64, 1>(rj_arith_v_cvt_pk_bf16_f32_w64); }

TEST(ConversionBf16StochasticW32, Arithmetic) { check<32, 2>(rj_arith_v_cvt_sr_bf16_f32_w32); }

TEST(ConversionBf16StochasticW64, Arithmetic) { check<64, 2>(rj_arith_v_cvt_sr_bf16_f32_w64); }

TEST(ConversionBf16StochasticPackW32, Arithmetic) {
  check<32, 3>(rj_arith_v_cvt_sr_pk_bf16_f32_w32);
}

TEST(ConversionBf16StochasticPackW64, Arithmetic) {
  check<64, 3>(rj_arith_v_cvt_sr_pk_bf16_f32_w64);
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
      const uint64_t flags = cpu | semantics | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
      const uint64_t mode = RJ_ARITH_CVT_SDWA | RJ_ARITH_ALU_OMOD_2;
      const int error = rj_arith_v_cvt_f32_bf16_w64(flags, ~0ULL, mode, values.v + 1, values.v);
      if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
          semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        EXPECT_EQ(error, RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        EXPECT_EQ(rj_arith_v_cvt_f32_bf16_w64(flags, 0, mode, nullptr, nullptr), error);
      } else {
        EXPECT_EQ(error, RJ_ARITH_SUCCESS);
      }
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(values.v[1][lane], error ? 0xdeadbeefU : expected[lane % 8]);
      }
    }
  }
}

TEST(ConversionBf16WidenW32Gfx950, Arithmetic) {
  check<32, 0, true>(rj_arith_v_cvt_f32_bf16_w32_gfx950);
}

TEST(ConversionBf16WidenW64Gfx950, Arithmetic) {
  check<64, 0, true>(rj_arith_v_cvt_f32_bf16_w64_gfx950);
}

TEST(ConversionBf16PackW32Gfx950, Arithmetic) {
  check<32, 1, true>(rj_arith_v_cvt_pk_bf16_f32_w32_gfx950);
}

TEST(ConversionBf16PackW64Gfx950, Arithmetic) {
  check<64, 1, true>(rj_arith_v_cvt_pk_bf16_f32_w64_gfx950);
}

TEST(ConversionBf16StochasticW32Gfx950, Arithmetic) {
  check<32, 2, true>(rj_arith_v_cvt_sr_bf16_f32_w32_gfx950);
}

TEST(ConversionBf16StochasticW64Gfx950, Arithmetic) {
  check<64, 2, true>(rj_arith_v_cvt_sr_bf16_f32_w64_gfx950);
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
           {uint64_t{0}, RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
            RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_ARITH_FP_DX10_CLAMP_OFF,
            RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_DX10_CLAMP_OFF}) {
        for (uint64_t omod :
             {uint64_t{0}, uint64_t(RJ_ARITH_ALU_OMOD_2), uint64_t(RJ_ARITH_ALU_OMOD_HALF)}) {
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
            const uint64_t mode = RJ_ARITH_CVT_SDWA | RJ_ARITH_ALU_HIGH_A | omod |
                                  (clamped ? RJ_ARITH_ALU_CLAMP : 0U);
            ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w32_gfx950(flags, 0x800000ffU, mode, w32_vals.v + 1,
                                                         w32_vals.v),
                      RJ_ARITH_SUCCESS);
            ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w64_gfx950(flags, 0x80000003000000ffULL, mode,
                                                         w64_vals.v + 1, w64_vals.v),
                      RJ_ARITH_SUCCESS);
            for (int lane = 0; lane < 64; ++lane) {
              const uint32_t expected = widen_gfx950_reference(
                  w64_vals.v[0][lane], flags, uint32_t(mode & ~uint64_t(RJ_ARITH_ALU_OMOD_MASK)));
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
      const uint64_t active_omod_flags =
          cpu | semantics | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS | RJ_ARITH_FP_DX10_CLAMP_OFF;
      for (auto [src_mod, expected_inf, expected_two] : {
               std::tuple{uint64_t(RJ_ARITH_ALU_ABS_A), 0x7f800000U, 0x40000000U},
               std::tuple{uint64_t(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A), 0xff800000U,
                          0xc0000000U},
           }) {
        Registers<2, 64> w32_src{}, w64_src{};
        w32_src.v[0][0] = 0xff803f80U;
        w32_src.v[0][1] = 0xc0003f80U;
        w64_src.v[0][0] = 0xff803f80U;
        w64_src.v[0][63] = 0xc0003f80U;
        const uint64_t mode =
            RJ_ARITH_CVT_SDWA | RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_OMOD_2 | src_mod;
        ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w32_gfx950(active_omod_flags, 0x3U, mode, w32_src.v + 1,
                                                     w32_src.v),
                  RJ_ARITH_SUCCESS);
        ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w64_gfx950(active_omod_flags, 1ULL | (1ULL << 63), mode,
                                                     w64_src.v + 1, w64_src.v),
                  RJ_ARITH_SUCCESS);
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
      {RJ_ARITH_FP_FLUSH_INPUT_DENORMALS, {0x00010000U, 0x80010000U}},
      {RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, {0, 0x80000000U}},
      {RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, {0, 0x80000000U}},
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
        ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w32_gfx950(flags, ~0U, 0, w32_vals.v + 1, w32_vals.v),
                  RJ_ARITH_SUCCESS);
        ASSERT_EQ(rj_arith_v_cvt_f32_bf16_w64_gfx950(flags, ~0ULL, 0, w64_vals.v + 1, w64_vals.v),
                  RJ_ARITH_SUCCESS);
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
