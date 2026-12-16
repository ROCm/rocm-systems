// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx950 scaled widening: inherited scaling/rounding, selectors, EXEC and
// overlapping storage, shared across FP4/FP8/BF8 and destination formats.

#include "common/conversion64_reference.h"
#include "common/fp8_conversion_reference.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <bit>
#include <cmath>
#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

// Independently decode OCP narrow values, emitting -qNaN on input NaNs.
float decode(int source, uint32_t raw) {
  if (source == 0) {
    int magnitude = raw & 7;
    float value = magnitude < 2 ? float(magnitude) / 2
                                : std::ldexp(float(2 + (magnitude & 1)), (magnitude >> 1) - 2);
    return raw & 8 ? -value : value;
  }
  uint32_t bits = fp8_conversion_reference(source == 2, uint8_t(raw));
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    bits = 0xffc00000U;
  }
  return std::bit_cast<float>(bits);
}

// Scale in double, round to FP32 and optional 16-bit RNE, honoring output denormal flush.
uint32_t reference(int source, int destination, uint32_t raw, uint32_t scale, bool flush_output) {
  int exponent = (scale >> 23) & 255;
  if (exponent == 255) {
    return destination == 0 ? 0xffc00000U : destination == 1 ? 0xfe00U : 0xffc0U;
  }
  float value = float(double(decode(source, raw)) * std::ldexp(1.0, exponent - 127));
  uint32_t bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return destination == 0 ? 0xffc00000U : destination == 1 ? 0xfe00U : 0xffc0U;
  }
  if (!destination) {
    return flush_output && (bits & 0x7f800000U) == 0 ? (bits & 0x80000000U) : bits;
  }
  int fraction = destination == 1 ? 10 : 7, bias = destination == 1 ? 15 : 127;
  uint32_t result = uint32_t(conversion_reencode(bits, 23, 127, fraction, bias));
  uint32_t infinity = destination == 1 ? 0x7c00U : 0x7f80U;
  return flush_output && (result & infinity) == 0 ? (result & 0x8000U) : result;
}

// Exercise finite range boundaries and special scale exponents, then share
// API, semantics, selector, inactive-lane and overlapping-register checks.
template <int Lanes, int Src, int Dst, bool Packed, typename Call> void check(Call call) {
  auto input = conversion_inputs<Lanes>(32);
  constexpr uint32_t codes[] = {0x807f7c00U, 0xfffe7e01U, 0x01807fffU, 0x7c007e80U};
  constexpr int exponents[] = {0, 1, 2, 100, 110, 126, 127, 128, 140, 150, 240, 254, 255};
  for (int lane = 0; lane < Lanes; ++lane) {
    input.v[2][lane] = (uint32_t(exponents[lane % 13]) << 23) | (input.v[2][lane] & 0x807fffffU);
    if (lane < 4 || lane % 13 == 12) {
      input.v[0][lane] = codes[lane % 4];
    }
  }
  constexpr uint64_t modifiers =
      (Packed && Src != 0 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : RJ_INTERNAL_ARITH_CVT_BYTE_3) |
      (!Packed && Dst == 1 ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0);
  check_conversion<Lanes, 2, 1, Packed && Dst == 0 ? 2 : 1, false>(
      call, input,
      [](uint64_t a, uint32_t b, uint32_t, uint32_t old, uint64_t flags, uint32_t mode) {
        int shift = Packed && Src != 0 ? (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)
                                       : 8 * int((mode >> 16) & 3);
        uint32_t raw = uint32_t(a >> shift);
        bool flush_output = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) != 0;
        uint64_t result = reference(Src, Dst, raw, b, flush_output);
        if constexpr (Packed) {
          result |= uint64_t(reference(Src, Dst, raw >> (Src == 0 ? 4 : 8), b, flush_output))
                    << (Dst == 0 ? 32 : 16);
        } else if constexpr (Dst == 1) {
          int destination_shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
          result = (old & ~(0xffffU << destination_shift)) | (result << destination_shift);
        }
        return result;
      },
      conversion_bits, modifiers, true, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0, Dst == 2);
}
} // namespace

// Check scaled FP8 to F32 pairs.
TEST(ScaledWidenF32FP8PackedW32, Arithmetic) {
  check<32, 1, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w32_gfx950);
}

// Check scaled FP8 to F32 pairs.
TEST(ScaledWidenF32FP8PackedW64, Arithmetic) {
  check<64, 1, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_fp8_w64_gfx950);
}

// Check scaled FP8 to F32 values.
TEST(ScaledWidenF32FP8SingleW32, Arithmetic) {
  check<32, 1, 0, false>(rj_internal_arith_v_cvt_scalef32_f32_fp8_w32_gfx950);
}

// Check scaled FP8 to F32 values.
TEST(ScaledWidenF32FP8SingleW64, Arithmetic) {
  check<64, 1, 0, false>(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950);
}

// Check scaled BF8 to F32 pairs.
TEST(ScaledWidenF32BF8PackedW32, Arithmetic) {
  check<32, 2, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w32_gfx950);
}

// Check scaled BF8 to F32 pairs.
TEST(ScaledWidenF32BF8PackedW64, Arithmetic) {
  check<64, 2, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_bf8_w64_gfx950);
}

// Check scaled BF8 to F32 values.
TEST(ScaledWidenF32BF8SingleW32, Arithmetic) {
  check<32, 2, 0, false>(rj_internal_arith_v_cvt_scalef32_f32_bf8_w32_gfx950);
}

// Check scaled BF8 to F32 values.
TEST(ScaledWidenF32BF8SingleW64, Arithmetic) {
  check<64, 2, 0, false>(rj_internal_arith_v_cvt_scalef32_f32_bf8_w64_gfx950);
}

// Check scaled FP4 to F32 pairs.
TEST(ScaledWidenF32FP4PackedW32, Arithmetic) {
  check<32, 0, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w32_gfx950);
}

// Check scaled FP4 to F32 pairs.
TEST(ScaledWidenF32FP4PackedW64, Arithmetic) {
  check<64, 0, 0, true>(rj_internal_arith_v_cvt_scalef32_pk_f32_fp4_w64_gfx950);
}

// Check scaled FP8 to F16 pairs.
TEST(ScaledWidenF16FP8PackedW32, Arithmetic) {
  check<32, 1, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w32_gfx950);
}

// Check scaled FP8 to F16 pairs.
TEST(ScaledWidenF16FP8PackedW64, Arithmetic) {
  check<64, 1, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_fp8_w64_gfx950);
}

// Check scaled FP8 to F16 values.
TEST(ScaledWidenF16FP8SingleW32, Arithmetic) {
  check<32, 1, 1, false>(rj_internal_arith_v_cvt_scalef32_f16_fp8_w32_gfx950);
}

// Check scaled FP8 to F16 values.
TEST(ScaledWidenF16FP8SingleW64, Arithmetic) {
  check<64, 1, 1, false>(rj_internal_arith_v_cvt_scalef32_f16_fp8_w64_gfx950);
}

// Check scaled BF8 to F16 pairs.
TEST(ScaledWidenF16BF8PackedW32, Arithmetic) {
  check<32, 2, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w32_gfx950);
}

// Check scaled BF8 to F16 pairs.
TEST(ScaledWidenF16BF8PackedW64, Arithmetic) {
  check<64, 2, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w64_gfx950);
}

// Check scaled BF8 to F16 values.
TEST(ScaledWidenF16BF8SingleW32, Arithmetic) {
  check<32, 2, 1, false>(rj_internal_arith_v_cvt_scalef32_f16_bf8_w32_gfx950);
}

// Check scaled BF8 to F16 values.
TEST(ScaledWidenF16BF8SingleW64, Arithmetic) {
  check<64, 2, 1, false>(rj_internal_arith_v_cvt_scalef32_f16_bf8_w64_gfx950);
}

// Check scaled FP4 to F16 pairs.
TEST(ScaledWidenF16FP4PackedW32, Arithmetic) {
  check<32, 0, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w32_gfx950);
}

// Check scaled FP4 to F16 pairs.
TEST(ScaledWidenF16FP4PackedW64, Arithmetic) {
  check<64, 0, 1, true>(rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w64_gfx950);
}

// Check scaled FP8 to BF16 pairs.
TEST(ScaledWidenBF16FP8PackedW32, Arithmetic) {
  check<32, 1, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w32_gfx950);
}

// Check scaled FP8 to BF16 pairs.
TEST(ScaledWidenBF16FP8PackedW64, Arithmetic) {
  check<64, 1, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w64_gfx950);
}

// Check scaled BF8 to BF16 pairs.
TEST(ScaledWidenBF16BF8PackedW32, Arithmetic) {
  check<32, 2, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w32_gfx950);
}

// Check scaled BF8 to BF16 pairs.
TEST(ScaledWidenBF16BF8PackedW64, Arithmetic) {
  check<64, 2, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_bf8_w64_gfx950);
}

// Check scaled FP4 to BF16 pairs.
TEST(ScaledWidenBF16FP4PackedW32, Arithmetic) {
  check<32, 0, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w32_gfx950);
}

// Check scaled FP4 to BF16 pairs.
TEST(ScaledWidenBF16FP4PackedW64, Arithmetic) {
  check<64, 0, 2, true>(rj_internal_arith_v_cvt_scalef32_pk_bf16_fp4_w64_gfx950);
}

// MI350X Wave 4A (w4a_scalef32_cvt_trapsts.bin): F32/F16 scaled widening latches
// OVERFLOW/UNDERFLOW/INEXACT in TRAPSTS (e.g. v_cvt_scalef32_f32_fp8_b0 idx=423:
// A=0xffc00456, scale=0x7f7fffff -> D=0x7f800000, TRAPSTS=0x28 even at MODE 0x3f0;
// idx=129 at MODE 0x200: A=0x7e01b881, scale=0x00800000 -> D=0x80000000, TRAPSTS=0x30),
// whereas BF16 scaled widening leaves TRAPSTS == 0 across all 8 guest MODE presets.
TEST(ScaledWidenCapturedCorners, Mi350xMode3RejectionVsBf16ZeroTrapsts) {
  for (uint64_t cpu : supported_cpu_levels()) {
    uint32_t d[64]{}, a[64]{}, s[64]{};
    d[0] = 0xdeadbeefU;
    a[0] = 0xffc00456U;
    s[0] = 0x7f7fffffU;
    uint32_t *dp = d;
    const uint32_t *ap = a, *sp = s;
    EXPECT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &sp),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    EXPECT_EQ(d[0], 0xdeadbeefU);
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1ULL, 0, &dp, &ap, &sp),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800000U);

    d[0] = 0xdeadbeefU;
    EXPECT_EQ(rj_internal_arith_v_cvt_scalef32_f16_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &sp),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
    EXPECT_EQ(d[0], 0xdeadbeefU);

    d[0] = 0xdeadbeefU;
    a[0] = 0x5656U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, &dp,
                  &ap, &sp),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f807f80U);
  }
}
