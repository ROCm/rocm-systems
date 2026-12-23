// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for pairwise FP32 conversion into packed RTZ FP16 or saturating I16/U16 results.

#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "conversion/helpers.h"
#include "conversion/packed_conversion_reference.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <bit>
#include <gtest/gtest.h>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

enum class PackedConversion { HalfRtz, Signed, Unsigned };

// Check paired 16-bit conversions and packed result ordering for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, bool Exact = true, bool StatusNoopExact = false,
          uint64_t StatusUnsupportedModifiers = 0, typename Call>
void check_packed(Call call, PackedConversion operation, bool sdwa = false,
                  bool preserves_status = false) {
  int op = int(operation);
  uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                       RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B |
                       RJ_INTERNAL_ARITH_ALU_CLAMP |
                       (op == 0 ? RJ_INTERNAL_ARITH_ALU_OMOD_HALF : 0);
  check_conversion<Lanes, 2, 1, 1, true>(
      call, conversion_inputs<Lanes>(32),
      [=](uint64_t a, uint32_t b, uint32_t, uint32_t, uint64_t flags, uint32_t mode) {
        uint32_t result = packed_conversion_reference(op, uint32_t(a), b, mode);
        if (op == 0 && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
          for (int shift : {0, 16}) {
            if (((result >> shift) & 0x7fffU) < 0x400U) {
              result &= ~(0x7fffU << shift);
            }
          }
        }
        return result;
      },
      [=](uint64_t actual, uint64_t expected, uint64_t flags, uint32_t mode) {
        if (op) {
          conversion_bits(actual, expected, flags, mode);
        } else {
          for (int shift : {0, 16}) {
            float a = f16_value(uint16_t(actual >> shift)),
                  e = f16_value(uint16_t(expected >> shift));
            conversion_float(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(e), 32);
          }
        }
      },
      modifiers, Exact,
      RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      sdwa ? RJ_INTERNAL_ARITH_CVT_SDWA : 0, /*status_free=*/true,
      /*status_noop_exact=*/StatusNoopExact, /*reports_status=*/false,
      /*reports_silent=*/preserves_status, /*sample_dpp=*/true, StatusUnsupportedModifiers);
}

} // namespace

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkRtzF16F32W32Gfx11, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, PackedConversion::HalfRtz,
                   /*sdwa=*/true,
                   /*preserves_status=*/true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkRtzF16F32W32Gfx12, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx12, PackedConversion::HalfRtz,
                   /*sdwa=*/false, /*preserves_status=*/true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkI16F32W32Gfx11, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_i16_f32_w32, PackedConversion::Signed, false, true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkI16F32W32Gfx12, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx12, PackedConversion::Signed, false,
                   true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkU16F32W32Gfx11, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_u16_f32_w32, PackedConversion::Unsigned, false, true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkU16F32W32Gfx12, Arithmetic) {
  check_packed<32>(rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx12, PackedConversion::Unsigned, false,
                   true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkRtzF16F32W64Gfx11, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64, PackedConversion::HalfRtz,
                   /*sdwa=*/true,
                   /*preserves_status=*/true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkRtzF16F32W64Gfx12, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx12, PackedConversion::HalfRtz,
                   /*sdwa=*/false, /*preserves_status=*/true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkI16F32W64Gfx11, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_i16_f32_w64, PackedConversion::Signed, false, true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkI16F32W64Gfx12, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx12, PackedConversion::Signed, false,
                   true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkU16F32W64Gfx11, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_u16_f32_w64, PackedConversion::Unsigned, false, true);
}

// Check paired 16-bit conversions and packed result ordering.
TEST(ConversionCvtPkU16F32W64Gfx12, Arithmetic) {
  check_packed<64>(rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx12, PackedConversion::Unsigned, false,
                   true);
}

// gfx1201 capture: RTZ packing quiets a signaling NaN.
TEST(ConversionPackedGfx12, ExactMatchesHardware) {
  expect_captured_conversion<2, 1>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx12, 0, 0x7f800001,
                                   0, 0, 0, 0x7e00);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkI16F32W32Gfx1250, Arithmetic) {
  check_packed<32, false>(rj_internal_arith_v_cvt_pk_i16_f32_w32_gfx1250, PackedConversion::Signed);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkI16F32W64Gfx1250, Arithmetic) {
  check_packed<64, false>(rj_internal_arith_v_cvt_pk_i16_f32_w64_gfx1250, PackedConversion::Signed);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkU16F32W32Gfx1250, Arithmetic) {
  check_packed<32, false>(rj_internal_arith_v_cvt_pk_u16_f32_w32_gfx1250,
                          PackedConversion::Unsigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkU16F32W64Gfx1250, Arithmetic) {
  check_packed<64, false>(rj_internal_arith_v_cvt_pk_u16_f32_w64_gfx1250,
                          PackedConversion::Unsigned);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkRtzF16F32W32Gfx1250, Arithmetic) {
  check_packed<32, false>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx1250,
                          PackedConversion::HalfRtz);
}

// gfx1250 inherits the gfx12 model but stays loose-only pending gfx1250 captures.
TEST(ConversionCvtPkRtzF16F32W64Gfx1250, Arithmetic) {
  check_packed<64, false>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx1250,
                          PackedConversion::HalfRtz);
}

// gfx942 shares the RDNA3 model and matches MI300X captures (including TRAPSTS == 0 across Wave
// 3A/3C plain and final_micro_closure mul:2/clamp captures in mode 3; unmeasured mul:4/div:2
// OMOD encodings return UNSUPPORTED_FP_STATUS in mode 3).
TEST(ConversionCvtPkRtzF16F32W32Gfx942, Arithmetic) {
  check_packed<32, true, true, RJ_INTERNAL_ARITH_ALU_OMOD_4>(
      rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942, PackedConversion::HalfRtz);
}

TEST(ConversionCvtPkRtzF16F32W64Gfx942, Arithmetic) {
  check_packed<64, true, true, RJ_INTERNAL_ARITH_ALU_OMOD_4>(
      rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx942, PackedConversion::HalfRtz);
}

// gfx950 shares the RDNA3/gfx942 model and matches MI350X captures (including TRAPSTS == 0 in
// mode 3).
TEST(ConversionCvtPkRtzF16F32W32Gfx950, Arithmetic) {
  check_packed<32, true, true>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx950,
                               PackedConversion::HalfRtz);
}

TEST(ConversionCvtPkRtzF16F32W64Gfx950, Arithmetic) {
  check_packed<64, true, true>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx950,
                               PackedConversion::HalfRtz);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 numeric model, including SDWA mode 2.
// RTZ preserves all sticky flags in mode 3.
TEST(ConversionCvtPkRtzF16F32W32Gfx10, Arithmetic) {
  check_packed<32, true>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10,
                         PackedConversion::HalfRtz,
                         /*sdwa=*/true, /*preserves_status=*/true);
}

TEST(ConversionCvtPkRtzF16F32W64Gfx10, Arithmetic) {
  check_packed<64, true>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10,
                         PackedConversion::HalfRtz,
                         /*sdwa=*/true, /*preserves_status=*/true);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030):
// non-SDWA mode 2 and status-preserving mode 3 acceptance across CPU backends.
// SDWA OMOD/CLAMP independence was measured separately by Probe 1B/6D,
// 2026-12-03, out1_gfx1010.txt and out1_gfx1030.txt: (1.0,2.0) -> 0x40003c00.
TEST(ConversionPackedGfx10, ExactMatchesHardwareAndSdwa) {
  using namespace rocjitsu::arith::test;
  expect_captured_conversion_gfx11<2, 1, 16>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10,
                                             0x1f0, 0, 0x7f800001, 0, 0, 0, 0x7e00U);
  expect_captured_conversion_gfx11<2, 1, 16>(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10,
                                             0x100, 0, 0x33800000, 0, 0, 0, 0);
  const uint32_t a[] = {0x3f800000U, 0x80000000U, 0x33800000U, 0x7fc02000U};
  const uint32_t b[] = {0x40000000U, 0x33800000U, 0xb3800000U, 0x7f800000U};
  const uint32_t golden[] = {0x40003c00U, 0x00008000U, 0x80000000U, 0x7c007e01U};
  for (uint32_t modifiers : {0U, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, RJ_INTERNAL_ARITH_ALU_CLAMP,
                             RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      Registers<3, 64> regs;
      for (int lane = 0; lane < 64; ++lane) {
        regs.v[0][lane] = a[lane % 4];
        regs.v[1][lane] = b[lane % 4];
      }
      uint32_t status = 0x100U;
      ASSERT_EQ(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                    ~0ULL, RJ_INTERNAL_ARITH_CVT_SDWA | modifiers, regs.v[2], regs.v[0], regs.v[1],
                    &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(regs.v[2][lane], golden[lane % 4]);
      }
      EXPECT_EQ(status, 0x100U);
      // RTZ raises no causes: mode 3 accepts the same encoding and preserves sticky status.
      ASSERT_EQ(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10(
                    cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                        RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                        RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF,
                    ~0ULL, RJ_INTERNAL_ARITH_CVT_SDWA | modifiers, regs.v[2], regs.v[0], regs.v[1],
                    &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(regs.v[2][lane], golden[lane % 4]);
      }
      EXPECT_EQ(status, 0x100U);
    }
  }
}

// gfx1100 (W7900, mkm2) hw1100-noieee lanes (2026-09-25, MODE.IEEE clear): RTZ packing quiets a
// signaling NaN even with IEEE clear and flushes a tiny result with output denormals flushed;
// integer packing saturates and clamps negatives to zero.
TEST(ConversionPackedGfx11, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, 0x1f0, 0, 0x7f800001, 0, 0, 0, 0x7e00U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, 0x100, 0, 0x33800000, 0, 0, 0, 0);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32, 0x1f0, 0, 0x3f800000, 0x3f800000, 0, 0,
      0x3c003c00U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 32>(
      rj_internal_arith_v_cvt_pk_i16_f32_w32, 0x1f0, 0, 0x7f7fffff, 0, 0, 0, 0x7fffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 32>(
      rj_internal_arith_v_cvt_pk_i16_f32_w32, 0x1f0, 0, 0x7f800000, 0, 0, 0, 0x7fffU);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 32>(
      rj_internal_arith_v_cvt_pk_u16_f32_w32, 0x1f0, 0, 0xbf800000, 0x00800000, 0, 0, 0);
}

// Legacy SDWA finalizes packed halves without applying a second multiplier.
TEST(ConversionCvtPkRtzF16F32W64Gfx11, SdwaOutput) {
  using namespace rocjitsu::arith::test;
  const uint32_t a[] = {0x3f800000U, 0x80000000U, 0x33800000U, 0x7fc02000U};
  const uint32_t b[] = {0x40000000U, 0x33800000U, 0xb3800000U, 0x7f800000U};
  const uint32_t golden[] = {0x40003c00U, 0, 0, 0x7c007e01U};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      Registers<3, 64> regs;
      for (int lane = 0; lane < 64; ++lane) {
        regs.v[0][lane] = a[lane % 4];
        regs.v[1][lane] = b[lane % 4];
      }
      const auto before = regs;
      uint32_t status = 0x100U;
      const int error = rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64(
          cpu | semantics | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, ~0ULL,
          RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF, regs.v[2], regs.v[0],
          regs.v[1], &status);
      if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
        EXPECT_EQ(error, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
        regs.expect_preserved(before, 0, 0);
      } else if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
        EXPECT_EQ(error, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
        regs.expect_preserved(before, 0, 0);
      } else {
        ASSERT_EQ(error, RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(regs.v[2][lane], golden[lane % 4]) << cpu << ':' << semantics << ':' << lane;
        }
      }
      EXPECT_EQ(status, 0x100U);
    }
  }
  EXPECT_EQ(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64(
                0, 0, RJ_INTERNAL_ARITH_CVT_SDWA | RJ_INTERNAL_ARITH_DPP16, nullptr, nullptr,
                nullptr, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
  EXPECT_EQ(rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx12(0, 0, RJ_INTERNAL_ARITH_CVT_SDWA,
                                                             nullptr, nullptr, nullptr, nullptr),
            RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
}
