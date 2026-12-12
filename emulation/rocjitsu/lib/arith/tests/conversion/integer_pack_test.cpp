// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for integer narrowing/extension and byte/halfword packing.

#include "conversion/helpers.h"
#include "conversion/integer_conversion_reference.h"
#include "conversion/pack_reference.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {

using namespace rocjitsu::arith::test;

enum class IntegerConversion {
  SignedWiden,
  UnsignedWiden,
  SignedPack,
  UnsignedPack,
  SaturateBytes,
  SaturateBytesFullWord
};

// Check integer narrowing/extension with modifiers and aliases for the supplied entry point.
template <int Lanes, int Operands, typename Call>
void check_integer(Call call, IntegerConversion operation) {
  int op = int(operation);
  auto input = conversion_inputs<Lanes>(16);
  // Signed limits and saturation boundaries for both packed sources.
  const uint32_t edges[] = {0xffffffffU, 0x80000000U, 0x7fffffffU, 32767, 32768,
                            65535,       65536,       255,         256};
  for (int reg : {0, 2}) {
    for (int lane = 0; lane < 9; ++lane) {
      input.v[reg][lane] = edges[(lane + reg) % 9];
    }
  }
  uint64_t modifiers = op < 2    ? RJ_ARITH_ALU_HIGH_A
                       : op == 4 ? RJ_ARITH_ALU_HIGH_D | RJ_ARITH_ALU_CLAMP
                       : op == 5 ? RJ_ARITH_ALU_HIGH_D | RJ_ARITH_ALU_CLAMP
                                 : 0;
  check_conversion<Lanes, Operands, 1, 1, true>(
      call, input,
      [=](uint64_t a, uint32_t b, uint32_t, uint32_t d, uint64_t, uint32_t mode) {
        return op == 5   ? pack_reference(bool(mode & RJ_ARITH_ALU_HIGH_D), uint32_t(a), b,
                                        mode & RJ_ARITH_ALU_HIGH_D ? d : 0)
               : op == 4 ? pack_reference(bool(mode & RJ_ARITH_ALU_HIGH_D), uint32_t(a), b, d)
                         : integer_conversion_reference(op, uint32_t(a), b, mode);
      },
      conversion_bits, modifiers, true);
}

// Check byte/halfword packing with modifiers and aliases for the supplied entry point.
// Exact is false for entry points that stay loose-only until their captures are reviewed.
template <int Lanes, bool Gfx12, bool Exact = true, bool StatusNoopExact = false, typename Call>
void check_pack(Call call) {
  check_conversion<Lanes, 2, 1, 1, true>(
      call, conversion_inputs<Lanes>(16),
      [](uint64_t a, uint32_t b, uint32_t, uint32_t d, uint64_t flags, uint32_t mode) {
        if (flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) {
          for (int shift : {0, 16}) {
            if (((a >> shift) & 0x7fffU) < 0x400U) {
              a &= ~(0x7fffULL << shift);
            }
            if (((b >> shift) & 0x7fffU) < 0x400U) {
              b &= ~(0x7fffU << shift);
            }
          }
        }
        int variant = 2 + bool(mode & RJ_ARITH_ALU_ABS_A) + 2 * bool(mode & RJ_ARITH_ALU_ABS_B) +
                      4 * bool(mode & RJ_ARITH_ALU_NEG_A) + 8 * bool(mode & RJ_ARITH_ALU_NEG_B) +
                      16 * bool(mode & RJ_ARITH_ALU_HIGH_A) + 32 * bool(mode & RJ_ARITH_ALU_HIGH_B);
        return pack_reference(variant, uint32_t(a), b, d, Gfx12 || (flags & RJ_ARITH_FP_IEEE_MODE));
      },
      conversion_bits,
      RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_NEG_B |
          RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_B,
      Exact,
      RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      /*separately_tested_modifiers=*/0, /*status_free=*/true, StatusNoopExact,
      /*reports_status=*/Gfx12 && Exact);
}

} // namespace

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionSatPkU8I16W32, Arithmetic) {
  check_integer<32, 1>(rj_arith_v_sat_pk_u8_i16_w32, IntegerConversion::SaturateBytes);
}

// Check byte/halfword packing with modifiers and aliases.
TEST(ConversionPackB32F16W32Gfx11, Arithmetic) {
  check_pack<32, false>(rj_arith_v_pack_b32_f16_w32);
}

// Check byte/halfword packing with modifiers and aliases.
TEST(ConversionPackB32F16W32Gfx12, Arithmetic) {
  check_pack<32, true>(rj_arith_v_pack_b32_f16_w32_gfx12);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionSatPkU8I16W64, Arithmetic) {
  check_integer<64, 1>(rj_arith_v_sat_pk_u8_i16_w64, IntegerConversion::SaturateBytes);
}

// Check byte/halfword packing with modifiers and aliases.
TEST(ConversionPackB32F16W64Gfx11, Arithmetic) {
  check_pack<64, false>(rj_arith_v_pack_b32_f16_w64);
}

// Check byte/halfword packing with modifiers and aliases.
TEST(ConversionPackB32F16W64Gfx12, Arithmetic) {
  check_pack<64, true>(rj_arith_v_pack_b32_f16_w64_gfx12);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtI32I16W32, Arithmetic) {
  check_integer<32, 1>(rj_arith_v_cvt_i32_i16_w32, IntegerConversion::SignedWiden);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtU32U16W32, Arithmetic) {
  check_integer<32, 1>(rj_arith_v_cvt_u32_u16_w32, IntegerConversion::UnsignedWiden);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtPkI16I32W32, Arithmetic) {
  check_integer<32, 2>(rj_arith_v_cvt_pk_i16_i32_w32, IntegerConversion::SignedPack);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtPkU16U32W32, Arithmetic) {
  check_integer<32, 2>(rj_arith_v_cvt_pk_u16_u32_w32, IntegerConversion::UnsignedPack);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtI32I16W64, Arithmetic) {
  check_integer<64, 1>(rj_arith_v_cvt_i32_i16_w64, IntegerConversion::SignedWiden);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtU32U16W64, Arithmetic) {
  check_integer<64, 1>(rj_arith_v_cvt_u32_u16_w64, IntegerConversion::UnsignedWiden);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtPkI16I32W64, Arithmetic) {
  check_integer<64, 2>(rj_arith_v_cvt_pk_i16_i32_w64, IntegerConversion::SignedPack);
}

// Check integer narrowing/extension with modifiers and aliases.
TEST(ConversionCvtPkU16U32W64, Arithmetic) {
  check_integer<64, 2>(rj_arith_v_cvt_pk_u16_u32_w64, IntegerConversion::UnsignedPack);
}

TEST(ConversionSatPkU8I16W32Gfx942, Arithmetic) {
  check_integer<32, 1>(rj_arith_v_sat_pk_u8_i16_w32_gfx942,
                       IntegerConversion::SaturateBytesFullWord);
}

TEST(ConversionSatPkU8I16W64Gfx942, Arithmetic) {
  check_integer<64, 1>(rj_arith_v_sat_pk_u8_i16_w64_gfx942,
                       IntegerConversion::SaturateBytesFullWord);
}

// gfx942 shares the RDNA3 packing model and matches MI300X captures, including non-DPP
// bit_exact_strict_with_fp_status with DX10_CLAMP-gated TRAPSTS.
TEST(ConversionPackB32F16W32Gfx942, Arithmetic) {
  check_pack<32, false, true, true>(rj_arith_v_pack_b32_f16_w32_gfx942);
}

TEST(ConversionPackB32F16W64Gfx942, Arithmetic) {
  check_pack<64, false, true, true>(rj_arith_v_pack_b32_f16_w64_gfx942);
}

// gfx950 shares the RDNA3/gfx942 packing model and matches MI350X captures.
TEST(ConversionPackB32F16W32Gfx950, Arithmetic) {
  check_pack<32, false, true, true>(rj_arith_v_pack_b32_f16_w32_gfx950);
}

TEST(ConversionPackB32F16W64Gfx950, Arithmetic) {
  check_pack<64, false, true, true>(rj_arith_v_pack_b32_f16_w64_gfx950);
}

namespace {
template <int Lanes, typename Call> void check_cdna_pack_trapsts(Call call) {
  using Mask = WaveMask<Lanes>;
  struct Case {
    uint32_t a, b;
    uint64_t mode;
    uint32_t expected_ieee0, expected_ieee1, trapsts_allow, trapsts_flush;
  };
  // Unselected halves carry sNaN/subnormal distractors to prove half-selection precedes TRAPSTS.
  const Case cases[] = {
      // sNaN in selected low half of A + normal B -> INVALID (0x01)
      {0x00017c01U, 0x7c013c00U, 0, 0x3c007c01U, 0x3c007e01U, RJ_ARITH_EXCEPTION_INVALID,
       RJ_ARITH_EXCEPTION_INVALID},
      // sNaN supplied only by selected high half of B (with ABS_B) -> INVALID (0x01)
      {0x7e003c00U, 0xfc013c00U, RJ_ARITH_ALU_HIGH_B | RJ_ARITH_ALU_ABS_B, 0x7c013c00U, 0x7e013c00U,
       RJ_ARITH_EXCEPTION_INVALID, RJ_ARITH_EXCEPTION_INVALID},
      // Subnormal in selected high half of B + normal A -> INPUT_DENORM (0x02) iff !flush_in
      {0x7c013c00U, 0x00017c01U, RJ_ARITH_ALU_HIGH_B, 0x00013c00U, 0x00013c00U,
       RJ_ARITH_EXCEPTION_INPUT_DENORM, 0U},
      // Subnormal + +Inf -> nonfinite half suppresses INPUT_DENORM (MI300X/MI350X Wave 3A/4A)
      {0x00000001U, 0x00007c00U, 0, 0x7c000001U, 0x7c000001U, 0U, 0U},
      // Subnormal + qNaN -> nonfinite half suppresses INPUT_DENORM and qNaN stays silent
      {0x00007e01U, 0x000003ffU, 0, 0x03ff7e01U, 0x03ff7e01U, 0U, 0U},
      // sNaN + subnormal in same lane -> INVALID only (exp==0x1f suppresses INPUT_DENORM)
      {0x7c010000U, 0x00010000U, RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_B | RJ_ARITH_ALU_NEG_A,
       0x0001fc01U, 0x0001fe01U, RJ_ARITH_EXCEPTION_INVALID, RJ_ARITH_EXCEPTION_INVALID},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool dx10_off : {false, true}) {
      for (bool flush_in : {false, true}) {
        for (bool ieee : {false, true}) {
          for (int alias : {0, 1, 2}) {
            for (const Case &tc : cases) {
              Registers<4, Lanes> regs{};
              for (int lane = 0; lane < Lanes; ++lane) {
                regs.v[0][lane] = 0x3c003c00U;
                regs.v[1][lane] = 0x3c003c00U;
                regs.v[2][lane] = 0xdeadbeefU;
              }
              const int target_lane = Lanes - 1;
              regs.v[0][target_lane] = tc.a;
              regs.v[1][target_lane] = tc.b;
              // Inactive lane 0 holds sNaN + subnormal and must never contribute TRAPSTS.
              regs.v[0][0] = 0x00017c01U;
              regs.v[1][0] = 0x00010001U;
              uint32_t *dst = regs.v[alias == 0 ? 2 : alias - 1];
              const uint64_t flags = cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                                     (dx10_off ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0) |
                                     (flush_in ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                                     (ieee ? RJ_ARITH_FP_IEEE_MODE : 0);
              uint32_t status = 0x40U;
              const Mask exec = Mask(1) << target_lane;
              ASSERT_EQ(call(flags, exec, tc.mode, &dst, regs.v, regs.v + 1, &status),
                        RJ_ARITH_SUCCESS);
              uint32_t want = ieee ? tc.expected_ieee1 : tc.expected_ieee0;
              if (flush_in) {
                if ((want & 0x7fffU) < 0x0400U) {
                  want &= ~0x7fffU;
                }
                if (((want >> 16) & 0x7fffU) < 0x0400U) {
                  want &= ~(0x7fffU << 16);
                }
              }
              EXPECT_EQ(dst[target_lane], want);
              const uint32_t cause =
                  dx10_off ? (flush_in ? tc.trapsts_flush : tc.trapsts_allow) : 0U;
              EXPECT_EQ(status, 0x40U | cause);
            }
          }
        }
      }
    }
    // Combined active lanes accumulate INVALID | INPUT_DENORM (0x03) when DX10_CLAMP == 0.
    Registers<3, Lanes> multi{};
    multi.v[0][0] = 0x00007c01U;
    multi.v[1][0] = 0x00003c00U;
    multi.v[0][Lanes - 1] = 0x00000001U;
    multi.v[1][Lanes - 1] = 0x00003c00U;
    uint32_t status = 0U;
    const Mask mask = Mask(1) | (Mask(1) << (Lanes - 1));
    ASSERT_EQ(
        call(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | RJ_ARITH_FP_DX10_CLAMP_OFF,
             mask, 0, multi.v + 2, multi.v, multi.v + 1, &status),
        RJ_ARITH_SUCCESS);
    EXPECT_EQ(status, RJ_ARITH_EXCEPTION_INVALID | RJ_ARITH_EXCEPTION_INPUT_DENORM);
  }
}
} // namespace

TEST(ConversionPackB32F16Cdna, Dx10ClampGatedTrapsts) {
  check_cdna_pack_trapsts<32>(rj_arith_v_pack_b32_f16_w32_gfx942);
  check_cdna_pack_trapsts<64>(rj_arith_v_pack_b32_f16_w64_gfx942);
  check_cdna_pack_trapsts<32>(rj_arith_v_pack_b32_f16_w32_gfx950);
  check_cdna_pack_trapsts<64>(rj_arith_v_pack_b32_f16_w64_gfx950);
}

// RDNA1/2 (gfx1010/gfx1030) empirically match the RDNA3 packing model across all 84 MODEs.
TEST(ConversionPackB32F16W32Gfx10, Arithmetic) {
  check_pack<32, false, true>(rj_arith_v_pack_b32_f16_w32_gfx10);
}

TEST(ConversionPackB32F16W64Gfx10, Arithmetic) {
  check_pack<64, false, true>(rj_arith_v_pack_b32_f16_w64_gfx10);
}

// RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) hardware captures (hw2-gfx1010 / hw2-gfx1030):
// IEEE=0 preserves sNaN half, IEEE=1 quiets it, input flush zeroes denormals, NEG_B toggles NaN
// sign.
TEST(ConversionPackB32F16Gfx10, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32_gfx10, 0x1f0, 0, 0x31d27c01, 0x31a90000, 0, 0, 0x7c01U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32_gfx10, 0x3f0, 0, 0x31d27c01, 0x31a90000, 0, 0, 0x7e01U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32_gfx10, 0x100, 0, 0x84ac0001, 0x50870400, 0, 0, 0x4000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32_gfx10, 0x1f0, RJ_ARITH_ALU_NEG_B, 0x5a140000, 0x7d077e00, 0, 0,
      0xfe000000U);
}

// gfx1250 inherits the gfx12 packing model, including its NaN quieting, but stays loose-only
// until the gfx1250 captures are reviewed.
TEST(ConversionPackB32F16W32Gfx1250, Arithmetic) {
  check_pack<32, true, false>(rj_arith_v_pack_b32_f16_w32_gfx1250);
}

TEST(ConversionPackB32F16W64Gfx1250, Arithmetic) {
  check_pack<64, true, false>(rj_arith_v_pack_b32_f16_w64_gfx1250);
}

// gfx1100 (W7900, mkm2) lanes: hw1100-noieee (2026-09-25, MODE.IEEE clear) keeps a signaling
// NaN half; hw2-gfx1100 (2026-10-06, IEEE set) quiets it; a denormal half flushes with input
// denormals flushed (0x100); NEG_B toggles the sign of a NaN half.
TEST(ConversionPackB32F16Gfx11, ExactMatchesHardware) {
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32, 0x1f0, 0, 0x31d27c01, 0x31a90000, 0, 0, 0x7c01U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32, 0x3f0, 0, 0x31d27c01, 0x31a90000, 0, 0, 0x7e01U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32, 0x100, 0, 0x84ac0001, 0x50870400, 0, 0, 0x4000000U);
  rocjitsu::arith::test::expect_captured_conversion_gfx11<2, 1, 16>(
      rj_arith_v_pack_b32_f16_w32, 0x1f0, RJ_ARITH_ALU_NEG_B, 0x5a140000, 0x7d077e00, 0, 0,
      0xfe000000U);
}

// gfx1201 hardware-verified status for v_pack_b32_f16: INV on sNaN, DEN on subnormal when
// input denormals are preserved.
TEST(ConversionPackB32F16Gfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t a, b;
    uint64_t fp_flags;
    uint32_t causes;
  } cases[] = {
      {0x3c00U, 0x4000U, 0, 0},
      {0x7c01U, 0x3c00U, 0, RJ_ARITH_EXCEPTION_INVALID},
      {0x3c00U, 0x7e00U, 0, 0},
      {0x0001U, 0x3c00U, 0, RJ_ARITH_EXCEPTION_INPUT_DENORM},
      {0x0001U, 0x3c00U, RJ_ARITH_FP_FLUSH_INPUT_DENORMALS, 0},
      {0x7c01U, 0x0001U, 0, RJ_ARITH_EXCEPTION_INVALID},
      {0x0001U, 0x7c01U, 0, RJ_ARITH_EXCEPTION_INVALID},
      {0x7e01U, 0x0001U, 0, 0},
      {0x0001U, 0x7c00U, 0, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &sample : cases) {
      Registers<3, 32> r;
      r.v[0][0] = sample.a;
      r.v[1][0] = sample.b;
      uint32_t status = 0x80U;
      ASSERT_EQ(rj_arith_v_pack_b32_f16_w32_gfx12(cpu | semantics | sample.fp_flags, 1U, 0, r.v + 2,
                                                  r.v, r.v + 1, &status),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | sample.causes);
    }
  }
}
