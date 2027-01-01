// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for signed and unsigned normalized 16-bit conversions.

#include "common/floating_point.h"
#include "conversion/helpers.h"
#include "conversion/normalized_reference.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <bit>
#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

enum class Normalized {
  SignedPackedFloat,
  UnsignedPackedFloat,
  SignedPackedHalf,
  UnsignedPackedHalf,
  SignedHalf,
  UnsignedHalf
};

// Check normalized conversion results and destination preservation for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, int Operands, bool Cdna = false, bool Exact = true, bool CdnaMode3 = false,
          bool AllowMode3Clamp = true, bool CdnaUnaryMode3 = false, typename Call>
void check_normalized(Call call, Normalized operation, bool rdna = false,
                      bool packed_high_d = false, bool clear_low = false) {
  int op = int(operation);
  auto input = conversion_inputs<Lanes>(op < 2 ? 32 : 16);
  // Retain edge classes, but spend the other lanes inside the nonsaturated
  // interval. Fractional products exercise nearest-even rounding.
  std::minstd_rand random;
  for (int reg : {0, 2}) {
    for (int lane = 16; lane < Lanes; ++lane) {
      if (op < 2) {
        input.v[reg][lane] =
            std::bit_cast<uint32_t>(float(int(random() >> 7) - 0x800000) * 0x1p-23f);
      } else {
        input.v[reg][lane] = random_f16_pair(random);
      }
    }
  }

  if (op == 2 || op == 3) {
    // Largest FP16 subnormals produce nonzero normalized integers unless
    // input flushing is enabled.
    input.v[0][16] = 0x83ff03ffU;
    input.v[2][17] = 0x03ff83ffU;
  }

  uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                       (CdnaUnaryMode3 ? 0 : RJ_INTERNAL_ARITH_ALU_CLAMP) |
                       (op >= 2 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0) |
                       (op >= 4 ? RJ_INTERNAL_ARITH_ALU_HIGH_D |
                                      (CdnaUnaryMode3 ? 0 : RJ_INTERNAL_ARITH_ALU_OMOD_HALF)
                                : RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                      (op >= 2 ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0));
  if (packed_high_d) {
    modifiers |= RJ_INTERNAL_ARITH_ALU_HIGH_D;
  }
  auto ref = [=](uint64_t a, uint32_t b, uint32_t, uint32_t d, uint64_t flags, uint32_t mode) {
    if (op >= 2 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS)) {
      auto flush = [](uint32_t word) {
        for (int shift : {0, 16}) {
          if (((word >> shift) & 0x7fff) < 0x400) {
            word &= ~(0x7fffU << shift);
          }
        }
        return word;
      };
      a = flush(uint32_t(a));
      b = flush(b);
    }
    uint32_t result = normalized_reference(op, uint32_t(a), b, d, mode);
    if (clear_low && (mode & RJ_INTERNAL_ARITH_ALU_HIGH_D)) {
      return result & 0xffff0000u;
    }
    if (Cdna) {
      if (!(mode & RJ_INTERNAL_ARITH_ALU_HIGH_D)) {
        result &= 0xffffU;
      }
    }
    return result;
  };
  check_conversion<Lanes, Operands, 1, 1, true>(
      call, input, ref, conversion_bits, modifiers, Exact,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
          (CdnaUnaryMode3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0),
      /*separately_tested_modifiers=*/
      CdnaUnaryMode3 ? (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK) : 0,
      /*status_free=*/rdna,
      /*status_noop_exact=*/CdnaMode3, /*reports_status=*/CdnaUnaryMode3 || (rdna && Operands == 1),
      /*reports_silent=*/rdna && Operands == 2, /*sample_dpp=*/true,
      AllowMode3Clamp ? 0 : RJ_INTERNAL_ARITH_ALU_CLAMP, /*dpp_status=*/!CdnaUnaryMode3);
  if constexpr (CdnaMode3) {
    using Mask = WaveMask<Lanes>;
    const uint64_t qualified_modifiers =
        modifiers & ~(AllowMode3Clamp ? uint64_t(0) : uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP));
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t guest : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                             RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
        for (uint64_t mode : {uint64_t(0), qualified_modifiers}) {
          for (uint32_t init_ts : {0U, 0x80000055U}) {
            auto r = input;
            uint32_t ts = init_ts;
            const uint64_t flags =
                cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | guest;
            int err = invoke_conversion(call, flags, ~Mask(0), mode, r.v + 6, &ts, r.v, r.v + 2);
            ASSERT_EQ(err, RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(ts, init_ts);
            for (int lane = 0; lane < Lanes; ++lane) {
              EXPECT_EQ(r.v[6][lane], ref(input.v[0][lane], input.v[2][lane], 0, input.v[6][lane],
                                          flags, uint32_t(mode)));
            }
          }
        }
      }
      if constexpr (!AllowMode3Clamp) {
        auto r = input;
        uint32_t ts = 0x55U;
        EXPECT_EQ(invoke_conversion(
                      call, cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                      ~Mask(0), RJ_INTERNAL_ARITH_ALU_CLAMP, r.v + 6, &ts, r.v, r.v + 2),
                  RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        r.expect_preserved(input, 0, 0);
        EXPECT_EQ(ts, 0x55U);
      }
      auto r = input;
      uint32_t ts = 0x55U;
      EXPECT_EQ(invoke_conversion(call,
                                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                                  ~Mask(0), RJ_INTERNAL_ARITH_DPP8, r.v + 6, &ts, r.v, r.v + 2),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      r.expect_preserved(input, 0, 0);
      EXPECT_EQ(ts, 0x55U);
    }
  }
}

} // namespace

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F32W32, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32,
                          Normalized::SignedPackedFloat, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F32W32, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32,
                          Normalized::UnsignedPackedFloat, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F16W32Gfx11, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32, Normalized::SignedPackedHalf,
                          true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F16W32Gfx12, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx12,
                          Normalized::SignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F16W32Gfx11, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32,
                          Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F16W32Gfx12, Arithmetic) {
  check_normalized<32, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx12,
                          Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtNormI16F16W32, Arithmetic) {
  check_normalized<32, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32, Normalized::SignedHalf, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtNormU16F16W32, Arithmetic) {
  check_normalized<32, 1>(rj_internal_arith_v_cvt_norm_u16_f16_w32, Normalized::UnsignedHalf, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F32W64, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64,
                          Normalized::SignedPackedFloat, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F32W64, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64,
                          Normalized::UnsignedPackedFloat, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F16W64Gfx11, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64, Normalized::SignedPackedHalf,
                          true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormI16F16W64Gfx12, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx12,
                          Normalized::SignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F16W64Gfx11, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64,
                          Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtPkNormU16F16W64Gfx12, Arithmetic) {
  check_normalized<64, 2>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx12,
                          Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtNormI16F16W64, Arithmetic) {
  check_normalized<64, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w64, Normalized::SignedHalf, true);
}

// Check normalized conversion results and destination preservation.
TEST(ConversionCvtNormU16F16W64, Arithmetic) {
  check_normalized<64, 1>(rj_internal_arith_v_cvt_norm_u16_f16_w64, Normalized::UnsignedHalf, true);
}

TEST(ConversionCvtNormI16F16W32Gfx942, Arithmetic) {
  check_normalized<32, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942, Normalized::SignedHalf);
}

TEST(ConversionCvtNormI16F16W64Gfx942, Arithmetic) {
  check_normalized<64, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942, Normalized::SignedHalf);
}

TEST(ConversionCvtNormU16F16W32Gfx942, Arithmetic) {
  check_normalized<32, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942, Normalized::UnsignedHalf);
}

TEST(ConversionCvtNormU16F16W64Gfx942, Arithmetic) {
  check_normalized<64, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942, Normalized::UnsignedHalf);
}

// gfx950 shares the gfx942 unary model and matches MI350X captures.
TEST(ConversionCvtNormI16F16W32Gfx950, Arithmetic) {
  check_normalized<32, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx950, Normalized::SignedHalf);
}

TEST(ConversionCvtNormI16F16W64Gfx950, Arithmetic) {
  check_normalized<64, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx950, Normalized::SignedHalf);
}

TEST(ConversionCvtNormU16F16W32Gfx950, Arithmetic) {
  check_normalized<32, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx950, Normalized::UnsignedHalf);
}

TEST(ConversionCvtNormU16F16W64Gfx950, Arithmetic) {
  check_normalized<64, 1, true, true, false, true, true>(
      rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx950, Normalized::UnsignedHalf);
}

// Check all 65,536 FP16 encodings against the TRAPSTS model calibrated on MI300X (gfx942, m300_w3a)
// and MI350X (gfx950, w4a + w5_p3) across 2,048 sampled inputs x 8 MODE presets per GPU:
// DX10_CLAMP == 1 suppresses TRAPSTS; otherwise V_CVT_NORM_{I16,U16}_F16 raise INVALID (0x01)
// only on signaling NaNs (never qNaN, +-Inf, or |x| > 1) and INPUT_DENORM (0x02) on unflushed
// FP16 subnormals.
TEST(ConversionCvtNorm16F16Cdna, TrapstsMatchesCalibratedModelAcrossAllHalfEncodings) {
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t sem = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (bool dx10_off : {false, true}) {
      for (bool flush_in : {false, true}) {
        const uint64_t flags = sem | (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
                               (flush_in ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
        for (int base = 0; base < 65536; base += 64) {
          uint32_t src[64], dst[64];
          const uint32_t *a = src;
          uint32_t *d = dst;
          uint32_t want = 0x80U;
          for (int i = 0; i < 64; ++i) {
            const uint16_t h = uint16_t(base + i);
            src[i] = h;
            if (dx10_off) {
              const uint16_t exp = (h >> 10) & 0x1fU;
              const uint16_t mant = h & 0x3ffU;
              if (exp == 0x1fU && mant != 0 && !(mant & 0x200U)) {
                want |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
              }
              if (!flush_in && exp == 0 && mant != 0) {
                want |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
              }
            }
          }
          for (auto fn : {rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942,
                          rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942,
                          rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx950,
                          rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx950}) {
            uint32_t ts = 0x80U;
            ASSERT_EQ(fn(flags, ~0ULL, 0, d, a, &ts), RJ_INTERNAL_ARITH_SUCCESS);
            ASSERT_EQ(ts, want) << "base=" << base;
          }
        }
        // Pin individual boundary encodings with a single active lane (lane 0 and lane 63, while
        // all inactive lanes hold sNaN 0x7c01) so OR-ing adjacent lanes cannot mask a spurious
        // INVALID on qNaN (0x7e00), +-Inf (0x7c00/0xfc00), or out-of-range 1.5 (0x3e00).
        const uint16_t kBoundaries[] = {
            0x0000U, 0x8000U, 0x0001U, 0x8001U, 0x03ffU, 0x83ffU, 0x0400U, 0x8400U,
            0x3800U, 0xb800U, 0x3c00U, 0xbc00U, 0x3e00U, 0xbe00U, 0x7bffU, 0xfbffU,
            0x7c00U, 0xfc00U, 0x7c01U, 0xfc01U, 0x7dffU, 0xfdffU, 0x7e00U, 0xfe00U,
        };
        for (uint16_t h : kBoundaries) {
          uint32_t want = 0U;
          if (dx10_off) {
            const uint16_t exp = (h >> 10) & 0x1fU;
            const uint16_t mant = h & 0x3ffU;
            if (exp == 0x1fU && mant != 0 && !(mant & 0x200U)) {
              want |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
            }
            if (!flush_in && exp == 0 && mant != 0) {
              want |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
            }
          }
          for (int active_lane : {0, 63}) {
            uint32_t src64[64], dst64[64];
            for (int i = 0; i < 64; ++i) {
              src64[i] = 0x7c01U; // Inactive lanes hold sNaN.
              dst64[i] = 0xdeadbeefU;
            }
            src64[active_lane] = h;
            const uint32_t *a64 = src64;
            uint32_t *d64 = dst64;
            const uint64_t mask = 1ULL << active_lane;
            for (auto fn : {rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx942,
                            rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx942,
                            rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx950,
                            rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx950}) {
              uint32_t ts = 0U;
              ASSERT_EQ(fn(flags, mask, 0, d64, a64, &ts), RJ_INTERNAL_ARITH_SUCCESS);
              ASSERT_EQ(ts, want) << "h=0x" << std::hex << h << " lane=" << active_lane;
            }
          }
        }
      }
    }
    uint32_t src[32]{0x7c010000U}, dst[32]{0xdeadbeefU};
    const uint32_t *a = src;
    uint32_t *d = dst;
    uint32_t ts = 0;
    ASSERT_EQ(rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942(
                  sem | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1U,
                  RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                      RJ_INTERNAL_ARITH_ALU_ABS_A,
                  d, a, &ts),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(ts, uint32_t(RJ_INTERNAL_ARITH_EXCEPTION_INVALID));
    for (uint64_t bad_mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
          uint64_t(RJ_INTERNAL_ARITH_DPP8)}) {
      dst[0] = 0xdeadbeefU;
      ts = 0x55U;
      EXPECT_EQ(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx950(sem, 1U, bad_mod, d, a, &ts),
                RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
      EXPECT_EQ(dst[0], 0xdeadbeefU);
      EXPECT_EQ(ts, 0x55U);
    }
    EXPECT_EQ(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(sem, 1U, 0, d, a, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(
        rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942(sem, 0U, 0, nullptr, nullptr, nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
  }
}

// gfx1201 captures: normalized results round once, saturate, and map NaNs to zero; the unary
// form keeps the high D half.
TEST(ConversionNormalizedGfx12, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32, 0, 0xa5fe3c00, 0, 0, d,
                                   0xa5a57fffU);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32, 0, 0xc5e03800, 0, 0, d,
                                   0xa5a54000U);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32, 0, 0xc7adb800, 0, 0, d,
                                   0xa5a5c000U);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32, 0, 0xfdfe7e00, 0, 0, d,
                                   0xa5a50000U);
  expect_captured_conversion<2, 1>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32, 0, 0x3f000000, 0, 0,
                                   0, 0x8000);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormI16F16W32Gfx1250, Arithmetic) {
  check_normalized<32, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx1250,
                                        Normalized::SignedPackedHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormI16F16W64Gfx1250, Arithmetic) {
  check_normalized<64, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx1250,
                                        Normalized::SignedPackedHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormU16F16W32Gfx1250, Arithmetic) {
  check_normalized<32, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx1250,
                                        Normalized::UnsignedPackedHalf);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormU16F16W64Gfx1250, Arithmetic) {
  check_normalized<64, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx1250,
                                        Normalized::UnsignedPackedHalf);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNormI16F16W32Gfx1250, Arithmetic) {
  check_normalized<32, 1, false, false>(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx1250,
                                        Normalized::SignedHalf);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNormI16F16W64Gfx1250, Arithmetic) {
  check_normalized<64, 1, false, false>(rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx1250,
                                        Normalized::SignedHalf);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNormU16F16W32Gfx1250, Arithmetic) {
  check_normalized<32, 1, false, false>(rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx1250,
                                        Normalized::UnsignedHalf);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtNormU16F16W64Gfx1250, Arithmetic) {
  check_normalized<64, 1, false, false>(rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx1250,
                                        Normalized::UnsignedHalf);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormI16F32W32Gfx1250, Arithmetic) {
  check_normalized<32, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx1250,
                                        Normalized::SignedPackedFloat);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormI16F32W64Gfx1250, Arithmetic) {
  check_normalized<64, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx1250,
                                        Normalized::SignedPackedFloat);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormU16F32W32Gfx1250, Arithmetic) {
  check_normalized<32, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx1250,
                                        Normalized::UnsignedPackedFloat);
}

// gfx1250 inherits the shared RDNA model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkNormU16F32W64Gfx1250, Arithmetic) {
  check_normalized<64, 2, false, false>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx1250,
                                        Normalized::UnsignedPackedFloat);
}

// gfx942 shares the RDNA3 packed normalized model and matches MI300X captures (including
// TRAPSTS == 0 across all 8 Wave 3A MODE presets in mode 3; unmeasured CLAMP rejects mode 3).
TEST(ConversionCvtPkNormI16F16W32Gfx942, Arithmetic) {
  check_normalized<32, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx942, Normalized::SignedPackedHalf);
}

TEST(ConversionCvtPkNormI16F16W64Gfx942, Arithmetic) {
  check_normalized<64, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx942, Normalized::SignedPackedHalf);
}

TEST(ConversionCvtPkNormU16F16W32Gfx942, Arithmetic) {
  check_normalized<32, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx942, Normalized::UnsignedPackedHalf);
}

TEST(ConversionCvtPkNormU16F16W64Gfx942, Arithmetic) {
  check_normalized<64, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx942, Normalized::UnsignedPackedHalf);
}

TEST(ConversionCvtPkNormI16F32W32Gfx942, Arithmetic) {
  check_normalized<32, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx942, Normalized::SignedPackedFloat);
}

TEST(ConversionCvtPkNormI16F32W64Gfx942, Arithmetic) {
  check_normalized<64, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx942, Normalized::SignedPackedFloat);
}

TEST(ConversionCvtPkNormU16F32W32Gfx942, Arithmetic) {
  check_normalized<32, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx942, Normalized::UnsignedPackedFloat);
}

TEST(ConversionCvtPkNormU16F32W64Gfx942, Arithmetic) {
  check_normalized<64, 2, false, true, true, false>(
      rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx942, Normalized::UnsignedPackedFloat);
}

// gfx950 shares the RDNA3/gfx942 model and matches MI350X captures (including TRAPSTS == 0
// across all 8 Wave 4A MODE presets in mode 3).
TEST(ConversionCvtPkNormI16F16W32Gfx950, Arithmetic) {
  check_normalized<32, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx950,
                                             Normalized::SignedPackedHalf);
}

TEST(ConversionCvtPkNormI16F16W64Gfx950, Arithmetic) {
  check_normalized<64, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx950,
                                             Normalized::SignedPackedHalf);
}

TEST(ConversionCvtPkNormU16F16W32Gfx950, Arithmetic) {
  check_normalized<32, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx950,
                                             Normalized::UnsignedPackedHalf);
}

TEST(ConversionCvtPkNormU16F16W64Gfx950, Arithmetic) {
  check_normalized<64, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx950,
                                             Normalized::UnsignedPackedHalf);
}

TEST(ConversionCvtPkNormI16F32W32Gfx950, Arithmetic) {
  check_normalized<32, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx950,
                                             Normalized::SignedPackedFloat);
}

TEST(ConversionCvtPkNormI16F32W64Gfx950, Arithmetic) {
  check_normalized<64, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx950,
                                             Normalized::SignedPackedFloat);
}

TEST(ConversionCvtPkNormU16F32W32Gfx950, Arithmetic) {
  check_normalized<32, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx950,
                                             Normalized::UnsignedPackedFloat);
}

TEST(ConversionCvtPkNormU16F32W64Gfx950, Arithmetic) {
  check_normalized<64, 2, false, true, true>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx950,
                                             Normalized::UnsignedPackedFloat);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 normalized conversion models across all
// 84 MODEs; unary forms retain low-half zero-extension for shared older-CDNA callers.
TEST(ConversionCvtNormI16F16W32Gfx10, Arithmetic) {
  check_normalized<32, 1, true, true>(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx10,
                                      Normalized::SignedHalf, true);
}

TEST(ConversionCvtNormI16F16W64Gfx10, Arithmetic) {
  check_normalized<64, 1, true, true>(rj_internal_arith_v_cvt_norm_i16_f16_w64_gfx10,
                                      Normalized::SignedHalf, true);
}

TEST(ConversionCvtNormU16F16W32Gfx10, Arithmetic) {
  check_normalized<32, 1, true, true>(rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx10,
                                      Normalized::UnsignedHalf, true);
}

TEST(ConversionCvtNormU16F16W64Gfx10, Arithmetic) {
  check_normalized<64, 1, true, true>(rj_internal_arith_v_cvt_norm_u16_f16_w64_gfx10,
                                      Normalized::UnsignedHalf, true);
}

TEST(ConversionCvtPkNormI16F16W32Gfx10, Arithmetic) {
  check_normalized<32, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx10,
                                       Normalized::SignedPackedHalf, true, /*packed_high_d=*/true,
                                       /*clear_low=*/true);
}

TEST(ConversionCvtPkNormI16F16W64Gfx10, Arithmetic) {
  check_normalized<64, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w64_gfx10,
                                       Normalized::SignedPackedHalf, true, /*packed_high_d=*/true,
                                       /*clear_low=*/true);
}

TEST(ConversionCvtPkNormU16F16W32Gfx10, Arithmetic) {
  check_normalized<32, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w32_gfx10,
                                       Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true,
                                       /*clear_low=*/true);
}

TEST(ConversionCvtPkNormU16F16W64Gfx10, Arithmetic) {
  check_normalized<64, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_u16_f16_w64_gfx10,
                                       Normalized::UnsignedPackedHalf, true, /*packed_high_d=*/true,
                                       /*clear_low=*/true);
}

TEST(ConversionCvtPkNormI16F32W32Gfx10, Arithmetic) {
  check_normalized<32, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w32_gfx10,
                                       Normalized::SignedPackedFloat, true);
}

TEST(ConversionCvtPkNormI16F32W64Gfx10, Arithmetic) {
  check_normalized<64, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_i16_f32_w64_gfx10,
                                       Normalized::SignedPackedFloat, true);
}

TEST(ConversionCvtPkNormU16F32W32Gfx10, Arithmetic) {
  check_normalized<32, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx10,
                                       Normalized::UnsignedPackedFloat, true);
}

TEST(ConversionCvtPkNormU16F32W64Gfx10, Arithmetic) {
  check_normalized<64, 2, false, true>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w64_gfx10,
                                       Normalized::UnsignedPackedFloat, true);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030).
TEST(ConversionNormalizedGfx10, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx10, 0, 0xa5fe3c00U,
                                   0, 0, d, 0x00007fffU);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx10, 0, 0xa6af7bffU,
                                   0, 0, d, 0x0000ffffU);
  expect_captured_conversion<2, 1>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx10, 0, 0x3c00U,
                                   0xbc00U, 0, 0, 0x80017fffU);
  // OP_SEL[3] moves the first converted half into bits 31:16, clearing bits 15:0.
  expect_captured_conversion_lane<2, 1>(rj_internal_arith_v_cvt_pk_norm_i16_f16_w32_gfx10,
                                        RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                                        RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D,
                                        0x34003800U, 0x3a003c00U, 0, d, 0x20000000U);
  expect_captured_conversion<2, 1>(rj_internal_arith_v_cvt_pk_norm_u16_f32_w32_gfx10, 0,
                                   0x3f800000U, 0xbf800000U, 0, 0, 0x0000ffffU);
}

// MI300X (2026-11-24) captures: unary normalized forms zero-extend low-half results and preserve
// bit[15:0] when HIGH_D is selected.
TEST(ConversionNormalizedGfx942, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942, 0, 0xa5fe3c00U,
                                   0, 0, d, 0x00007fffU);
  expect_captured_conversion<1, 1>(rj_internal_arith_v_cvt_norm_u16_f16_w32_gfx942, 0, 0xa6af7bffU,
                                   0, 0, d, 0x0000ffffU);
  expect_captured_conversion_lane<1, 1>(
      rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx942, RJ_INTERNAL_ARITH_FP_IEEE_MODE,
      RJ_INTERNAL_ARITH_ALU_HIGH_D, 0xa5fe3c00U, 0, 0, d, 0x7fffa5a5U);
}

// gfx1100 (W7900, mkm2) hw1100-noieee lanes (2026-09-25, MODE.IEEE clear): NaN sources
// normalize to zero, saturation clamps at the limit, min normal scales below one half, and the
// FP16 min normal flushes to zero only with input denormals flushed (0x100). Unary forms keep
// the captured 0xa5a5 high half.
TEST(ConversionNormalizedGfx11, ExactMatchesHardware) {
  constexpr uint64_t d = 0xa5a5a5a5U;
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_norm_u16_f16_w32, 0x1f0, 0, 0xa6af7bff, 0, 0, d, 0xa5a5ffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_norm_u16_f16_w32, 0x1f0, 0, 0x91a07c00, 0, 0, d, 0xa5a5ffffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<1, 1, 16>(
      rj_internal_arith_v_cvt_norm_i16_f16_w32, 0x100, 0, 0xdfdd0001, 0, 0, d, 0xa5a50000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 32>(
      rj_internal_arith_v_cvt_pk_norm_i16_f32_w32, 0x1f0, 0, 0x00800000, 0x7fc00000, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 32>(
      rj_internal_arith_v_cvt_pk_norm_u16_f32_w32, 0x1f0, 0, 0x00800000, 0x00800000, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_internal_arith_v_cvt_pk_norm_i16_f16_w32, 0x100, 0, 0xfcca0001, 0x59ad0400, 0, 0,
      0x20000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_internal_arith_v_cvt_pk_norm_u16_f16_w32, 0x1f0, 0, 0xb37c0400, 0xa4bb7e00, 0, 0, 4);
}

TEST(NormalizedHalfStatus, ClassifiesSelectedHalfBeforeAnAliasedWrite) {
  uint32_t words[32] = {0x7c010001u};
  uint32_t *d = words;
  const uint32_t *a = words;
  uint32_t state = 0x40;
  const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  ASSERT_EQ(rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx12(flags, 1, RJ_INTERNAL_ARITH_ALU_HIGH_A,
                                                           d, a, &state),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(state, 0x40u | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
  words[0] = 0xabcd0001;
  ASSERT_EQ(rj_internal_arith_v_cvt_norm_i16_f16_w32(flags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF, 1,
                                                     0, d, a, &state),
            RJ_INTERNAL_ARITH_SUCCESS);
  EXPECT_EQ(state,
            0x40u | RJ_INTERNAL_ARITH_EXCEPTION_INVALID | RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM);
}

// MODE 0xf0 captures of v_cvt_norm_i16_f16_e64 (gfx1100, gfx1201): every nonzero OMOD suppresses
// INVALID and INPUT_DENORM on gfx1100 only; CLAMP suppresses them on both.
TEST(NormalizedHalfStatus, OmodSuppressesOnlyBeforeGfx12AndClampSuppressesEverywhere) {
  using Entry = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *, uint32_t *);
  const Entry entries[] = {rj_internal_arith_v_cvt_norm_i16_f16_w32,
                           rj_internal_arith_v_cvt_norm_i16_f16_w32_gfx12};
  for (int gfx12 = 0; gfx12 < 2; ++gfx12) {
    {
      const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      for (const auto &[input, cause] : {std::pair{0x7c01u, 0x1u}, std::pair{0x0001u, 0x2u}}) {
        for (uint64_t omod = 0; omod < 4; ++omod) {
          for (uint64_t clamp : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP)}) {
            uint32_t words[32] = {input};
            uint32_t *d = words + 0;
            const uint32_t *a = words;
            uint32_t state = 0;
            ASSERT_EQ(entries[gfx12](semantics | (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF),
                                     1, omod * RJ_INTERNAL_ARITH_ALU_OMOD_2 | clamp, d, a, &state),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ(words[0] & 0xffffu, 0u);
            EXPECT_EQ(state, clamp || (omod && !gfx12) ? 0u : cause)
                << gfx12 << '/' << semantics << '/' << input << '/' << omod << '/' << clamp;
          }
        }
      }
    }
  }
}
