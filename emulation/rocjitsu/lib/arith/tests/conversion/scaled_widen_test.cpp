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
      conversion_bits, modifiers, true, RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 0, Dst == 2,
      /*status_noop_exact=*/false, /*reports_status=*/Dst != 2);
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

// MI350X Wave 4A & Wave 5: F32/F16 scaled widening latches OVERFLOW | INEXACT (0x28)
// on finite overflow and UNDERFLOW | INEXACT (0x30) on inexact or output-flushed
// subnormals across all DX10_CLAMP settings (preserving exact F16 subnormals and
// ignoring BF8 +/-Inf and FP8/BF8 NaNs), whereas BF16 scaled widening leaves TRAPSTS
// unchanged (Wave 4A 8 presets, with PK_BF16_FP8 also replayed across all 30 Wave 5 presets).
TEST(ScaledWidenCapturedCorners, Mi350xMode3TrapstsAndBf16ZeroTrapsts) {
  for (uint64_t cpu : supported_cpu_levels()) {
    uint32_t d[64]{}, a[64]{}, s[64]{};
    uint32_t trapsts = 0x01U;
    d[0] = 0xdeadbeefU;
    a[0] = 0xffc00456U;
    s[0] = 0x7f7fffffU;
    EXPECT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(d[0], 0xdeadbeefU);
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f800000U);
    EXPECT_EQ(trapsts, 0x29U);

    // Flushed F32 subnormal product latches UNDERFLOW | INEXACT (0x30); preserved is exact (0x00).
    a[0] = 0x7e01b881U;
    s[0] = 0x00800000U;
    trapsts = 0U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                  1ULL, 0, d, a, s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x80000000U);
    EXPECT_EQ(trapsts, 0x30U);
    trapsts = 0U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_f32_fp8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(trapsts, 0U);

    // F16 exact subnormal (0.5 * 2^-20 = 2^-21 -> 0x0008) vs inexact subnormal (0.5 * 2^-24 = 0).
    d[0] = 0xdead0000U;
    a[0] = 0x01U;
    s[0] = 0x35800000U;
    trapsts = 0U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x00000008U);
    EXPECT_EQ(trapsts, 0U);
    s[0] = 0x33800000U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_pk_f16_fp4_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x00000000U);
    EXPECT_EQ(trapsts, 0x30U);

    // BF8 +/-Inf (0x7c / 0xfc) widens to +/-Inf without OVERFLOW | INEXACT.
    a[0] = 0xfc7cU;
    s[0] = 0x7f000000U;
    trapsts = 0U;
    ASSERT_EQ(rj_internal_arith_v_cvt_scalef32_pk_f16_bf8_w64_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a,
                  s, &trapsts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0xfc007c00U);
    EXPECT_EQ(trapsts, 0U);

    d[0] = 0xdeadbeefU;
    a[0] = 0x5656U;
    s[0] = 0x7f7fffffU;
    ASSERT_EQ(
        rj_internal_arith_v_cvt_scalef32_pk_bf16_fp8_w64_gfx950(
            cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1ULL, 0, d, a, s),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(d[0], 0x7f807f80U);
  }
}
