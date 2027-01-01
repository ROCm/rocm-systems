// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Wide low-precision widening: cross-register fields, gfx950 exponent scales and
// gfx1250 E8M0 byte scales, preserved lanes, and overlapping destinations.

#include "common/contracts.h"
#include "common/conversion64_reference.h"
#include "common/cpu.h"
#include "common/integer.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include <bit>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Decode finite fields mathematically, supplying OCP special encodings explicitly.
// Scale in FP32 and round to the output format using the independent reference.
uint32_t reference(int source, int destination, uint32_t code, int scale, bool saturate,
                   bool byte_scale, bool flush_output) {
  if (scale == 255) {
    if (byte_scale) {
      return destination == 0 ? 0x7fc00000U : destination == 1 ? 0x7e00U : 0x7fc0U;
    }
    return destination == 0 ? 0xffc00000U : destination == 1 ? 0xfe00U : 0xffc0U;
  }
  int width = source == 0 ? 4 : source >= 3 ? 6 : 8;
  int fraction = source == 0 ? 1 : (source == 1 || source == 3) ? 3 : 2;
  int bias = source == 1 ? 7 : source == 2 ? 15 : source == 4 ? 3 : 1;
  int sign = (code >> (width - 1)) & 1;
  int magnitude_bits = code & ((1 << (width - 1)) - 1);
  int exponent = magnitude_bits >> fraction, mantissa = code & ((1 << fraction) - 1);
  double magnitude = std::ldexp(double(exponent ? (1 << fraction) + mantissa : mantissa),
                                (exponent ? exponent : 1) - bias - fraction);
  float decoded = float(sign ? -magnitude : magnitude);
  if ((source == 1 && magnitude_bits == 127) || (source == 2 && magnitude_bits > 124)) {
    decoded = std::bit_cast<float>((uint32_t(sign) << 31) | 0x7fc00000U);
  } else if (source == 2 && magnitude_bits == 124) {
    decoded = std::bit_cast<float>((uint32_t(sign) << 31) | 0x7f800000U);
  }
  float multiplier =
      scale == 255 ? std::bit_cast<float>(0x7fc00000U) : float(std::ldexp(1.0, scale - 127));
  float value = decoded * multiplier;
  uint32_t bits = std::bit_cast<uint32_t>(value);
  if (!destination) {
    return flush_output && (bits & 0x7f800000U) == 0 ? (bits & 0x80000000U) : bits;
  }
  uint32_t result = uint32_t(
      conversion_reencode(bits, 23, 127, destination == 1 ? 10 : 7, destination == 1 ? 15 : 127));
  uint32_t infinity = destination == 1 ? 0x7c00U : 0x7f80U;
  if (saturate && (bits & 0x7fffffffU) < 0x7f800000U && (result & 0x7fff) == infinity) {
    --result;
  }
  return flush_output && (result & infinity) == 0 ? (result & 0x8000U) : result;
}

// Share each entry point's API contract, deterministic data, exact reference
// for this inherited model, and a small set of EXEC/aliasing combinations.
template <int Lanes, int Source, int Dst, bool ByteScale = false, typename Call>
void check(Call call) {
  using Mask = WaveMask<Lanes>;
  constexpr int width = Source == 0 ? 4 : Source >= 3 ? 6 : 8;
  constexpr int elements = ByteScale ? (width == 6 ? 16 : 8) : 32;
  constexpr int words = Dst == 0 ? elements : elements / 2;
  Registers<40, Lanes> input;
  std::minstd_rand random;
  constexpr int exponents[] = {0, 1, 100, 110, 126, 127, 128, 140, 150, 240, 254, 255};
  for (int reg = 0; reg < 40; ++reg) {
    for (int lane = 0; lane < Lanes; ++lane) {
      input.v[reg][lane] = random_word(random);
    }
  }
  for (int lane = 0; lane < Lanes; ++lane) {
    if constexpr (ByteScale) {
      input.v[6][lane] = 0;
      for (int byte = 0; byte < 4; ++byte) {
        input.v[6][lane] |= uint32_t(exponents[(lane + byte * 3) % 12]) << (byte * 8);
      }
    } else {
      input.v[6][lane] = (uint32_t(exponents[lane % 12]) << 23) | (input.v[6][lane] & 0x807fffffU);
    }
  }
  expect_invalid_flags(
      [&](uint64_t flags, uint64_t mode) {
        if constexpr (!ByteScale && Dst != 2) {
          uint32_t trapsts = 0;
          return call(flags, ~Mask(0), mode, nullptr, nullptr, nullptr, &trapsts);
        } else {
          return call(flags, ~Mask(0), mode, nullptr, nullptr, nullptr);
        }
      },
      ByteScale ? RJ_INTERNAL_ARITH_CVT_BYTE_3 : 0);
  if constexpr (!ByteScale && Dst != 2) {
    auto unchanged = input;
    EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(1), 0,
                   unchanged.v + 8, unchanged.template operand<elements * width / 32>(0),
                   unchanged.v[6], nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    unchanged.expect_preserved(input, 8, 0);
    EXPECT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, Mask(0), 0,
                   unchanged.v + 8, unchanged.template operand<elements * width / 32>(0),
                   unchanged.v[6], nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
  }
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (int scenario = 0; scenario < 5; ++scenario) {
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << scenario);
        Mask exec_mask = exec_mask_for_case<Lanes>(scenario);
        uint64_t flags =
            cpu | semantics | (scenario % 2 ? RJ_INTERNAL_ARITH_FP16_OVFL : 0) |
            (!ByteScale && (scenario & 2) ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
        int destination = scenario == 0 ? 8 : scenario == 2 ? 0 : scenario == 3 ? 3 : 6;
        int shift = ByteScale ? (scenario % 4) * 8 : 23;
        uint64_t mode = ByteScale ? uint64_t(scenario % 4) << 16 : 0;
        auto actual = input;
        const uint32_t initial_trapsts = (scenario & 1) ? 0x55U : 0U;
        uint32_t trapsts = initial_trapsts;
        int error = [&] {
          if constexpr (!ByteScale && Dst != 2) {
            return call(flags, exec_mask, mode, actual.v + destination,
                        actual.template operand<elements * width / 32>(0), actual.v[6], &trapsts);
          } else {
            return call(flags, exec_mask, mode, actual.v + destination,
                        actual.template operand<elements * width / 32>(0), actual.v[6]);
          }
        }();
        bool exact = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||
                     semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
        bool rejected = ByteScale && exact;
        ASSERT_EQ(error, rejected ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                                  : RJ_INTERNAL_ARITH_SUCCESS);
        auto expected = input;
        uint32_t expected_causes = 0;
        if (!rejected) {
          for (int lane = 0; lane < Lanes; ++lane) {
            int scale = (input.v[6][lane] >> shift) & 255;
            if (!((exec_mask >> lane) & 1)) {
              continue;
            }
            for (int element = 0; element < elements; ++element) {
              // Assemble bits independently of the implementation's word-crossing extraction.
              uint32_t code = 0;
              for (int bit = 0; bit < width; ++bit) {
                int offset = element * width + bit;
                code |= ((input.v[offset / 32][lane] >> (offset % 32)) & 1) << bit;
              }
              uint32_t value = reference(
                  Source, Dst, code, scale, ByteScale && (flags & RJ_INTERNAL_ARITH_FP16_OVFL),
                  ByteScale, flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
              if (!ByteScale && Dst != 2 && scale != 255 && (code & 31U) != 0U) {
                int fraction = Source == 3 ? 3 : 2;
                int bias = Source == 4 ? 3 : 1;
                int sign = (code >> 5) & 1;
                int mag_bits = code & 31;
                int exp_c = mag_bits >> fraction, mant_c = mag_bits & ((1 << fraction) - 1);
                double mag = std::ldexp(double(exp_c ? (1 << fraction) + mant_c : mant_c),
                                        (exp_c ? exp_c : 1) - bias - fraction);
                float prod = float((sign ? -mag : mag) * std::ldexp(1.0, scale - 127));
                if (Dst == 0) {
                  if ((value & 0x7fffffffU) == 0x7f800000U) {
                    expected_causes |=
                        RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
                  } else if ((value & 0x7fffffffU) == 0U) {
                    expected_causes |=
                        RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
                  }
                } else {
                  float roundtrip =
                      std::bit_cast<float>(uint32_t(conversion_reencode(value, 10, 15, 23, 127)));
                  if ((value & 0x7fffU) == 0x7c00U) {
                    expected_causes |=
                        RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
                  } else if ((value & 0x7c00U) == 0U && roundtrip != prod) {
                    expected_causes |=
                        RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
                  }
                }
              }
              int reg = destination + (Dst == 0 ? element : element / 2);
              if (Dst == 0 || element % 2 == 0) {
                expected.v[reg][lane] = value;
              } else {
                expected.v[reg][lane] |= value << 16;
              }
            }
          }
        }
        if constexpr (!ByteScale && Dst != 2) {
          EXPECT_EQ(trapsts,
                    initial_trapsts |
                        (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                             ? expected_causes
                             : 0U));
        }
        for (int reg = 0; reg < words; ++reg) {
          for (int lane = 0; lane < Lanes; ++lane) {
            EXPECT_EQ(actual.v[destination + reg][lane], expected.v[destination + reg][lane])
                << "word=" << reg << ", lane=" << lane;
          }
        }
        actual.expect_preserved(input, destination, rejected ? 0 : words);
      }
    }
    if constexpr (!ByteScale && Dst != 2) {
      // Isolate element 31 (bits [31:26] of source word 5) on the last lane so skipping element 31
      // or raising UNDERFLOW | INEXACT on exact preserved F16 subnormals is caught immediately.
      const int lane = Lanes - 1;
      const Mask one_lane = Mask(1) << lane;
      auto run_elem31 = [&](uint32_t code31, uint32_t scale_bits, bool flush_out,
                            uint32_t *last_out = nullptr) {
        Registers<40, Lanes> isolated{};
        for (int r = 0; r < 6; ++r) {
          isolated.v[r][lane] = 0U;
        }
        isolated.v[5][lane] = (code31 & 0x3fU) << 26;
        isolated.v[6][lane] = scale_bits;
        uint32_t trapsts = 0U;
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                               (flush_out ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0U);
        EXPECT_EQ(call(flags, one_lane, 0, isolated.v + 8, isolated.template operand<6>(0),
                       isolated.v[6], &trapsts),
                  RJ_INTERNAL_ARITH_SUCCESS);
        if (last_out != nullptr) {
          *last_out = isolated.v[8 + words - 1][lane];
        }
        return trapsts;
      };
      EXPECT_EQ(run_elem31(0x1fU, 0x7f000000U, false),
                RJ_INTERNAL_ARITH_EXCEPTION_OVERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
      if constexpr (Dst == 0) {
        EXPECT_EQ(run_elem31(0x01U, 0x00000000U, false), 0U);
        EXPECT_EQ(run_elem31(0x01U, 0x00000000U, true),
                  RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
      } else {
        constexpr uint32_t kOneCode = Source == 4 ? 0x0cU : 0x08U;
        uint32_t out15 = 0;
        EXPECT_EQ(run_elem31(kOneCode, 0x33800000U, false, &out15), 0U);
        EXPECT_EQ(out15, 0x00010000U);
        EXPECT_EQ(run_elem31(kOneCode, 0x33800000U, true, &out15),
                  RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
        EXPECT_EQ(out15, 0x00000000U);
        EXPECT_EQ(run_elem31(kOneCode + 1U, 0x33800000U, false, &out15),
                  RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW | RJ_INTERNAL_ARITH_EXCEPTION_INEXACT);
        EXPECT_EQ(out15, 0x00010000U);
      }
    }
  }
}
} // namespace

TEST(ScaledWideFP6F32W32, Arithmetic) {
  check<32, 3, 0>(rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w32_gfx950);
}

TEST(ScaledWideFP6F32W64, Arithmetic) {
  check<64, 3, 0>(rj_internal_arith_v_cvt_scalef32_pk32_f32_fp6_w64_gfx950);
}

TEST(ScaledWideFP6F16W32, Arithmetic) {
  check<32, 3, 1>(rj_internal_arith_v_cvt_scalef32_pk32_f16_fp6_w32_gfx950);
}

TEST(ScaledWideFP6F16W64, Arithmetic) {
  check<64, 3, 1>(rj_internal_arith_v_cvt_scalef32_pk32_f16_fp6_w64_gfx950);
}

TEST(ScaledWideFP6BF16W32, Arithmetic) {
  check<32, 3, 2>(rj_internal_arith_v_cvt_scalef32_pk32_bf16_fp6_w32_gfx950);
}

TEST(ScaledWideFP6BF16W64, Arithmetic) {
  check<64, 3, 2>(rj_internal_arith_v_cvt_scalef32_pk32_bf16_fp6_w64_gfx950);
}

TEST(ScaledWideBF6F32W32, Arithmetic) {
  check<32, 4, 0>(rj_internal_arith_v_cvt_scalef32_pk32_f32_bf6_w32_gfx950);
}

TEST(ScaledWideBF6F32W64, Arithmetic) {
  check<64, 4, 0>(rj_internal_arith_v_cvt_scalef32_pk32_f32_bf6_w64_gfx950);
}

TEST(ScaledWideBF6F16W32, Arithmetic) {
  check<32, 4, 1>(rj_internal_arith_v_cvt_scalef32_pk32_f16_bf6_w32_gfx950);
}

TEST(ScaledWideBF6F16W64, Arithmetic) {
  check<64, 4, 1>(rj_internal_arith_v_cvt_scalef32_pk32_f16_bf6_w64_gfx950);
}

TEST(ScaledWideBF6BF16W32, Arithmetic) {
  check<32, 4, 2>(rj_internal_arith_v_cvt_scalef32_pk32_bf16_bf6_w32_gfx950);
}

TEST(ScaledWideBF6BF16W64, Arithmetic) {
  check<64, 4, 2>(rj_internal_arith_v_cvt_scalef32_pk32_bf16_bf6_w64_gfx950);
}

TEST(ScaledWideFP6F32W32Gfx1250, Arithmetic) {
  check<32, 3, 0, true>(rj_internal_arith_v_cvt_scale_pk16_f32_fp6_w32_gfx1250);
}

TEST(ScaledWideFP6F16W32Gfx1250, Arithmetic) {
  check<32, 3, 1, true>(rj_internal_arith_v_cvt_scale_pk16_f16_fp6_w32_gfx1250);
}

TEST(ScaledWideFP6BF16W32Gfx1250, Arithmetic) {
  check<32, 3, 2, true>(rj_internal_arith_v_cvt_scale_pk16_bf16_fp6_w32_gfx1250);
}

TEST(ScaledWideBF6F32W32Gfx1250, Arithmetic) {
  check<32, 4, 0, true>(rj_internal_arith_v_cvt_scale_pk16_f32_bf6_w32_gfx1250);
}

TEST(ScaledWideBF6F16W32Gfx1250, Arithmetic) {
  check<32, 4, 1, true>(rj_internal_arith_v_cvt_scale_pk16_f16_bf6_w32_gfx1250);
}

TEST(ScaledWideBF6BF16W32Gfx1250, Arithmetic) {
  check<32, 4, 2, true>(rj_internal_arith_v_cvt_scale_pk16_bf16_bf6_w32_gfx1250);
}

TEST(ScaledWideFP4F32W32Gfx1250, Arithmetic) {
  check<32, 0, 0, true>(rj_internal_arith_v_cvt_scale_pk8_f32_fp4_w32_gfx1250);
}

TEST(ScaledWideFP4F16W32Gfx1250, Arithmetic) {
  check<32, 0, 1, true>(rj_internal_arith_v_cvt_scale_pk8_f16_fp4_w32_gfx1250);
}

TEST(ScaledWideFP4BF16W32Gfx1250, Arithmetic) {
  check<32, 0, 2, true>(rj_internal_arith_v_cvt_scale_pk8_bf16_fp4_w32_gfx1250);
}

TEST(ScaledWideFP8F32W32Gfx1250, Arithmetic) {
  check<32, 1, 0, true>(rj_internal_arith_v_cvt_scale_pk8_f32_fp8_w32_gfx1250);
}

TEST(ScaledWideFP8F16W32Gfx1250, Arithmetic) {
  check<32, 1, 1, true>(rj_internal_arith_v_cvt_scale_pk8_f16_fp8_w32_gfx1250);
}

TEST(ScaledWideFP8BF16W32Gfx1250, Arithmetic) {
  check<32, 1, 2, true>(rj_internal_arith_v_cvt_scale_pk8_bf16_fp8_w32_gfx1250);
}

TEST(ScaledWideBF8F32W32Gfx1250, Arithmetic) {
  check<32, 2, 0, true>(rj_internal_arith_v_cvt_scale_pk8_f32_bf8_w32_gfx1250);
}

TEST(ScaledWideBF8F16W32Gfx1250, Arithmetic) {
  check<32, 2, 1, true>(rj_internal_arith_v_cvt_scale_pk8_f16_bf8_w32_gfx1250);
}

TEST(ScaledWideBF8BF16W32Gfx1250, Arithmetic) {
  check<32, 2, 2, true>(rj_internal_arith_v_cvt_scale_pk8_bf16_bf8_w32_gfx1250);
}
