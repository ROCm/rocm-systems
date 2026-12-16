// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP8/BF8 widening, including packed source selections.

#include "common/fp8_conversion_reference.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Decode the inherited unsigned E5M3 format without production conversion helpers.
uint32_t e5m3_reference(uint8_t code) {
  if (code == 255) {
    return 0x7fc00000U;
  }
  int exponent = code >> 3;
  unsigned significand = (code & 7) + (exponent ? 8 : 0);
  return uint32_t(conversion_encode(false, significand, (exponent ? exponent : 1) - 18, 23, 127));
}

// Check FP8/BF8 widening and packed source selection for the supplied entry point.
template <int Lanes, bool Packed, bool Bf8, int Arch = 12, bool Half = false, typename Call>
void check_fp8_widen(Call call) {
  auto input = conversion_inputs<Lanes>(32);
  // Keep every class in both selected bytes, including NaNs and signed zeros.
  const uint32_t edge[] = {0x807f7c00U, 0xfffe7e01U, 0x01807fffU, 0x7c007e80U};
  for (int lane = 0; lane < 4; ++lane) {
    input.v[0][lane] = edge[lane];
  }
  constexpr bool unqualified_clamp = Half && Arch == 1250 && !Packed && !Bf8;
  check_conversion<Lanes, 1, 1, Packed && !Half ? 2 : 1, !Packed>(
      call, input,
      [](uint64_t a, uint32_t, uint32_t, uint32_t old, uint64_t flags, uint32_t mode) {
        int shift =
            Packed ? (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0) : 8 * ((mode >> 16) & 3);
        auto decode = [&](uint8_t code) {
          uint32_t raw = Arch == 1250 && (mode & RJ_INTERNAL_ARITH_ALU_CLAMP)
                             ? e5m3_reference(code)
                             : fp8_conversion_reference(Bf8, code, Arch == 942);
          if constexpr (Half) {
            uint32_t result = uint32_t(conversion_reencode(raw, 23, 127, 10, 15));
            if ((flags & RJ_INTERNAL_ARITH_FP16_OVFL) && (raw & 0x7fffffff) < 0x7f800000 &&
                (result & 0x7fff) == 0x7c00) {
              --result;
            }
            // Of the OCP formats only BF8 reaches FP16 subnormals.
            if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) && !(result & 0x7c00)) {
              result &= 0x8000;
            }
            return result;
          }
          return raw;
        };
        uint64_t result = decode(uint8_t(a >> shift));
        if constexpr (Packed) {
          result |= uint64_t(decode(uint8_t(a >> (shift + 8)))) << (Half ? 16 : 32);
        } else if constexpr (Half) {
          int destination_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
          result = (old & ~(0xffffU << destination_shift)) | (result << destination_shift);
        }
        return result;
      },
      conversion_bits,
      (Packed ? RJ_INTERNAL_ARITH_ALU_HIGH_A : RJ_INTERNAL_ARITH_CVT_BYTE_3) |
          (Arch == 1250 && !unqualified_clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0) |
          (Half ? RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                      RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_HIGH_D |
                      (unqualified_clamp ? 0 : RJ_INTERNAL_ARITH_ALU_CLAMP)
                : 0),
      Arch != 1251, Half ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0,
      unqualified_clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0);
}
} // namespace

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtF32Fp8W32, Arithmetic) {
  check_fp8_widen<32, false, false>(rj_internal_arith_v_cvt_f32_fp8_w32);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtF32Bf8W32, Arithmetic) {
  check_fp8_widen<32, false, true>(rj_internal_arith_v_cvt_f32_bf8_w32);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtPkF32Fp8W32, Arithmetic) {
  check_fp8_widen<32, true, false>(rj_internal_arith_v_cvt_pk_f32_fp8_w32);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtPkF32Bf8W32, Arithmetic) {
  check_fp8_widen<32, true, true>(rj_internal_arith_v_cvt_pk_f32_bf8_w32);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtF32Fp8W64, Arithmetic) {
  check_fp8_widen<64, false, false>(rj_internal_arith_v_cvt_f32_fp8_w64);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtF32Bf8W64, Arithmetic) {
  check_fp8_widen<64, false, true>(rj_internal_arith_v_cvt_f32_bf8_w64);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtPkF32Fp8W64, Arithmetic) {
  check_fp8_widen<64, true, false>(rj_internal_arith_v_cvt_pk_f32_fp8_w64);
}

// Check FP8/BF8 widening and packed source selection.
TEST(ConversionCvtPkF32Bf8W64, Arithmetic) {
  check_fp8_widen<64, true, true>(rj_internal_arith_v_cvt_pk_f32_bf8_w64);
}

TEST(ConversionCvtF32Fp8W32Gfx942, Arithmetic) {
  check_fp8_widen<32, false, false, 942>(rj_internal_arith_v_cvt_f32_fp8_w32_gfx942);
}

TEST(ConversionCvtF32Fp8W64Gfx942, Arithmetic) {
  check_fp8_widen<64, false, false, 942>(rj_internal_arith_v_cvt_f32_fp8_w64_gfx942);
}

TEST(ConversionCvtF32Bf8W32Gfx942, Arithmetic) {
  check_fp8_widen<32, false, true, 942>(rj_internal_arith_v_cvt_f32_bf8_w32_gfx942);
}

TEST(ConversionCvtF32Bf8W64Gfx942, Arithmetic) {
  check_fp8_widen<64, false, true, 942>(rj_internal_arith_v_cvt_f32_bf8_w64_gfx942);
}

TEST(ConversionCvtPkF32Fp8W32Gfx942, Arithmetic) {
  check_fp8_widen<32, true, false, 942>(rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx942);
}

TEST(ConversionCvtPkF32Fp8W64Gfx942, Arithmetic) {
  check_fp8_widen<64, true, false, 942>(rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx942);
}

TEST(ConversionCvtPkF32Bf8W32Gfx942, Arithmetic) {
  check_fp8_widen<32, true, true, 942>(rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx942);
}

TEST(ConversionCvtPkF32Bf8W64Gfx942, Arithmetic) {
  check_fp8_widen<64, true, true, 942>(rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx942);
}

TEST(ConversionCvtF32Fp8W32Gfx950, Arithmetic) {
  check_fp8_widen<32, false, false, 950>(rj_internal_arith_v_cvt_f32_fp8_w32_gfx950);
}

TEST(ConversionCvtF32Fp8W64Gfx950, Arithmetic) {
  check_fp8_widen<64, false, false, 950>(rj_internal_arith_v_cvt_f32_fp8_w64_gfx950);
}

TEST(ConversionCvtF32Bf8W32Gfx950, Arithmetic) {
  check_fp8_widen<32, false, true, 950>(rj_internal_arith_v_cvt_f32_bf8_w32_gfx950);
}

TEST(ConversionCvtF32Bf8W64Gfx950, Arithmetic) {
  check_fp8_widen<64, false, true, 950>(rj_internal_arith_v_cvt_f32_bf8_w64_gfx950);
}

TEST(ConversionCvtPkF32Fp8W32Gfx950, Arithmetic) {
  check_fp8_widen<32, true, false, 950>(rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx950);
}

TEST(ConversionCvtPkF32Fp8W64Gfx950, Arithmetic) {
  check_fp8_widen<64, true, false, 950>(rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx950);
}

TEST(ConversionCvtPkF32Bf8W32Gfx950, Arithmetic) {
  check_fp8_widen<32, true, true, 950>(rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx950);
}

TEST(ConversionCvtPkF32Bf8W64Gfx950, Arithmetic) {
  check_fp8_widen<64, true, true, 950>(rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx950);
}

// The tiny format domain also checks the inherited model for every byte encoding.
TEST(ConversionCdnaFp8, AllCodes) {
  using Call = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *);
  const Call calls[] = {
      rj_internal_arith_v_cvt_f32_fp8_w64_gfx942, rj_internal_arith_v_cvt_f32_bf8_w64_gfx942,
      rj_internal_arith_v_cvt_f32_fp8_w64_gfx950, rj_internal_arith_v_cvt_f32_bf8_w64_gfx950,
      rj_internal_arith_v_cvt_f32_fp8_w64_gfx1250};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (int operation = 0; operation < 5; ++operation) {
      for (int start = 0; start < 256; start += 64) {
        uint32_t source[64], result[64];
        for (int lane = 0; lane < 64; ++lane) {
          source[lane] = start + lane;
        }
        uint32_t *d = result;
        const uint32_t *a = source;
        uint64_t mode = operation == 4 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0;
        ASSERT_EQ(calls[operation](cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT, ~0ULL,
                                   mode, &d, &a),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          uint8_t code = uint8_t(start + lane);
          uint32_t expected = operation == 4
                                  ? e5m3_reference(code)
                                  : fp8_conversion_reference(operation & 1, code, operation < 2);
          EXPECT_EQ(result[lane], expected);
        }
      }
    }
  }
}

TEST(ConversionCvtF32Fp8W32Gfx1250, Arithmetic) {
  check_fp8_widen<32, false, false, 1250>(rj_internal_arith_v_cvt_f32_fp8_w32_gfx1250);
}

TEST(ConversionCvtF32Fp8W64Gfx1250, Arithmetic) {
  check_fp8_widen<64, false, false, 1250>(rj_internal_arith_v_cvt_f32_fp8_w64_gfx1250);
}

TEST(ConversionCvtF32Bf8W32Gfx1250, Arithmetic) {
  check_fp8_widen<32, false, true, 1251>(rj_internal_arith_v_cvt_f32_bf8_w32_gfx1250);
}

TEST(ConversionCvtF32Bf8W64Gfx1250, Arithmetic) {
  check_fp8_widen<64, false, true, 1251>(rj_internal_arith_v_cvt_f32_bf8_w64_gfx1250);
}

TEST(ConversionCvtPkF32Fp8W32Gfx1250, Arithmetic) {
  check_fp8_widen<32, true, false, 1251>(rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx1250);
}

TEST(ConversionCvtPkF32Fp8W64Gfx1250, Arithmetic) {
  check_fp8_widen<64, true, false, 1251>(rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx1250);
}

TEST(ConversionCvtPkF32Bf8W32Gfx1250, Arithmetic) {
  check_fp8_widen<32, true, true, 1251>(rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx1250);
}

TEST(ConversionCvtPkF32Bf8W64Gfx1250, Arithmetic) {
  check_fp8_widen<64, true, true, 1251>(rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx1250);
}

TEST(ConversionGfx1250WidenLooseOnly, Bf8NanCode0x7dAndPackedStrictRejection) {
  for (uint64_t cpu : supported_cpu_levels()) {
    uint32_t src[64], d0[64], d1[64];
    const uint32_t *a = src;
    uint32_t *d[] = {d0, d1};
    for (int lane = 0; lane < 64; ++lane) {
      src[lane] = 0x7d7d7d7dU;
    }
    auto reset_dst = [&]() {
      for (int lane = 0; lane < 64; ++lane) {
        d0[lane] = 0xdeadbeefU;
        d1[lane] = 0xdeadbeefU;
      }
    };
    for (uint64_t strict : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      reset_dst();
      EXPECT_EQ(rj_internal_arith_v_cvt_f32_bf8_w32_gfx1250(cpu | strict, ~0U, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_cvt_f32_bf8_w64_gfx1250(cpu | strict, ~0ULL, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_cvt_pk_f32_fp8_w32_gfx1250(cpu | strict, ~0U, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx1250(cpu | strict, ~0ULL, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_cvt_pk_f32_bf8_w32_gfx1250(cpu | strict, ~0U, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx1250(cpu | strict, ~0ULL, 0, d, &a),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(d0[lane], 0xdeadbeefU);
        EXPECT_EQ(d1[lane], 0xdeadbeefU);
      }
    }
    const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT;
    reset_dst();
    ASSERT_EQ(rj_internal_arith_v_cvt_f32_bf8_w64_gfx1250(flags, ~0ULL, 0, d, &a),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d0[0], 0xffc00000U);
    EXPECT_EQ(d0[63], 0xffc00000U);
    reset_dst();
    ASSERT_EQ(rj_internal_arith_v_cvt_pk_f32_bf8_w64_gfx1250(flags, ~0ULL, 0, d, &a),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d0[0], 0xffc00000U);
    EXPECT_EQ(d1[0], 0xffc00000U);
    reset_dst();
    ASSERT_EQ(rj_internal_arith_v_cvt_pk_f32_fp8_w64_gfx1250(flags, ~0ULL, 0, d, &a),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d0[0], 0x43d00000U);
    EXPECT_EQ(d1[0], 0x43d00000U);
  }
}

TEST(ConversionCvtF16Fp8W32, Arithmetic) {
  check_fp8_widen<32, false, false, 1250, true>(rj_internal_arith_v_cvt_f16_fp8_w32);
}

TEST(ConversionCvtF16Fp8W64, Arithmetic) {
  check_fp8_widen<64, false, false, 1250, true>(rj_internal_arith_v_cvt_f16_fp8_w64);
}

TEST(ConversionCvtPkF16Fp8W32, Arithmetic) {
  check_fp8_widen<32, true, false, 950, true>(rj_internal_arith_v_cvt_pk_f16_fp8_w32);
}

TEST(ConversionCvtPkF16Fp8W64, Arithmetic) {
  check_fp8_widen<64, true, false, 950, true>(rj_internal_arith_v_cvt_pk_f16_fp8_w64);
}

TEST(ConversionCvtF16Bf8W32, Arithmetic) {
  check_fp8_widen<32, false, true, 950, true>(rj_internal_arith_v_cvt_f16_bf8_w32);
}

TEST(ConversionCvtF16Bf8W64, Arithmetic) {
  check_fp8_widen<64, false, true, 950, true>(rj_internal_arith_v_cvt_f16_bf8_w64);
}

TEST(ConversionCvtPkF16Bf8W32, Arithmetic) {
  check_fp8_widen<32, true, true, 950, true>(rj_internal_arith_v_cvt_pk_f16_bf8_w32);
}

TEST(ConversionCvtPkF16Bf8W64, Arithmetic) {
  check_fp8_widen<64, true, true, 950, true>(rj_internal_arith_v_cvt_pk_f16_bf8_w64);
}

// MI455X captures (c5_8192 corpus, bf16 input class; gpu0 VALU suite agrees): every FP8/BF8 NaN
// widens to the negative canonical NaN, and FP16 subnormal results flush to signed zero under
// MODE.FP_DENORM f16 output flush (d00/d11/d30) but not d22/d33.
TEST(ConversionGfx1250Fp8Widen, Mi455xWitnesses) {
  const uint32_t source[] = {0x7f81007fU, 0x5fed5affU, 0xe88cba7dU, 0xb48ab6fdU,
                             0x7f810001U, 0x40007f81U, 0xb1a97103U, 0x007fff7fU};
  constexpr int count = sizeof(source) / sizeof(source[0]);
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t strict = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
    for (bool flush : {false, true}) {
      const uint64_t flags = strict | (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
      uint32_t a_lanes[64] = {}, d_lanes[64];
      for (int lane = 0; lane < count; ++lane) {
        a_lanes[lane] = source[lane];
      }
      const uint32_t *a = a_lanes;
      uint32_t *d = d_lanes;
      auto run = [&](auto call, uint64_t mask) {
        for (uint32_t &value : d_lanes) {
          value = 0xdead0000U;
        }
        ASSERT_EQ(call(flags, mask, 0, &d, &a), RJ_INTERNAL_ARITH_SUCCESS);
      };
      // FP8 0x7f/0xff and BF8 0x7d/0xfd/0x7f/0xff.
      run(rj_internal_arith_v_cvt_f16_fp8_w64, 0x3);
      EXPECT_EQ(d_lanes[0], 0xdeadfe00U);
      EXPECT_EQ(d_lanes[1], 0xdeadfe00U);
      run(rj_internal_arith_v_cvt_f16_bf8_w64, 0x7f);
      for (int lane = 0; lane < 4; ++lane) {
        EXPECT_EQ(d_lanes[lane], 0xdeadfe00U) << lane;
      }
      EXPECT_EQ(d_lanes[4], flush ? 0xdead0000U : 0xdead0100U);
      EXPECT_EQ(d_lanes[5], flush ? 0xdead8000U : 0xdead8100U);
      EXPECT_EQ(d_lanes[6], flush ? 0xdead0000U : 0xdead0300U);
      run(rj_internal_arith_v_cvt_pk_f16_fp8_w64, 0x80);
      EXPECT_EQ(d_lanes[7], 0xfe00fe00U);
      run(rj_internal_arith_v_cvt_pk_f16_bf8_w64, 0x20);
      EXPECT_EQ(d_lanes[5], flush ? 0xfe008000U : 0xfe008100U);
      if (!flush) {
        run(rj_internal_arith_v_cvt_f32_fp8_w64_gfx1250, 0x3);
        EXPECT_EQ(d_lanes[0], 0xffc00000U);
        EXPECT_EQ(d_lanes[1], 0xffc00000U);
      }
    }
  }
}

// Unsigned E5M3 (CLAMP) widening to FP16 has no hardware capture: strict modes
// refuse it before touching outputs, while best-effort keeps E5M3 subnormals.
TEST(ConversionCvtF16Fp8Gfx1250, E5M3RefusedInStrictModes) {
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT),
          uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS),
          uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT)}) {
      for (uint64_t flush : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)}) {
        const bool strict = semantics != RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT;
        // E5M3 code 0x01 is its smallest subnormal, 2^-17, which is FP16 subnormal 0x0080.
        uint32_t source[64], result[64];
        for (int lane = 0; lane < 64; ++lane) {
          source[lane] = 0x01;
          result[lane] = 0xdeadbeefU;
        }
        uint32_t *d = result;
        const uint32_t *a = source;
        const int status = rj_internal_arith_v_cvt_f16_fp8_w64(cpu | semantics | flush, ~0ULL,
                                                               RJ_INTERNAL_ARITH_ALU_CLAMP, &d, &a);
        SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << flush);
        if (strict) {
          EXPECT_EQ(status, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          EXPECT_EQ(result[0], 0xdeadbeefU);
          EXPECT_EQ(rj_internal_arith_v_cvt_f16_fp8_w64(cpu | semantics | flush, 0,
                                                        RJ_INTERNAL_ARITH_ALU_CLAMP, &d, &a),
                    RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);

        } else {
          ASSERT_EQ(status, RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(result[0] & 0xffffU, 0x0080U);
          EXPECT_EQ(result[63] & 0xffffU, 0x0080U);
        }
      }
    }
  }
}
