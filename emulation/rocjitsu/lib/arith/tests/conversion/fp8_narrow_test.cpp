// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP16/FP32 narrowing to FP8/BF8, including stochastic rounding.

#include "conversion/fp8_narrow_reference.h"
#include "conversion/helpers.h"
#include "rj_arith/detail/rj_arith_conversion.h"

#include <gtest/gtest.h>
#include <span>
#include <stdint.h>
#include <type_traits>

namespace {

using namespace rocjitsu::arith::test;

// Check FP8/BF8 narrowing, packing, and destination preservation for the supplied entry point.
template <int Lanes, bool Stochastic, bool Bf8, int Arch = 12, bool Half = false, typename Call>
void check_fp8_narrow(Call call) {
  auto input = conversion_inputs<Lanes>(Half ? 16 : 32);
  // Midpoints and neighbors exercise discarded mantissa bits; seed extremes
  // distinguish truncation-before-seed-addition from ordinary stochastic rounding.
  const uint32_t edges[] = {0x3f880000U, 0x3f87ffffU, 0x3f880001U, 0x3f980000U,
                            0x3fa00000U, 0x3f9fffffU, 0x3fa00001U, 0x3b000001U,
                            0x37800001U, 0x43e80000U, 0x47700000U};
  for (int lane = 0; lane < 11; ++lane) {
    if constexpr (!Half) {
      input.v[0][lane + 16] = edges[lane];
    }
  }
  if constexpr (Half) {
    const uint32_t half_edges[] = {0x3c403c40U, 0x3c3f3c41U, 0x7c007bffU, 0x00010001U, 0xfc017c01U};
    for (int lane = 0; lane < 5; ++lane) {
      input.v[0][lane + 16] = half_edges[lane];
    }
  }
  if constexpr (Stochastic) {
    for (int lane = 0; lane < 16; ++lane) {
      input.v[2][lane] = lane % 2 ? UINT32_MAX : 0;
    }
  }
  uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                       (Stochastic ? RJ_INTERNAL_ARITH_CVT_BYTE_3
                                   : RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B |
                                         RJ_INTERNAL_ARITH_ALU_HIGH_D);
  modifiers |= RJ_INTERNAL_ARITH_ALU_CLAMP;
  if constexpr (Arch != 12) {
    modifiers |=
        RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B;
  }
  // gfx1250 strict modes refuse CLAMP; ClampRefusedInStrictModes covers it.
  constexpr uint64_t clamp_tested_separately = Arch == 1250 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0;
  modifiers &= ~clamp_tested_separately;
  if constexpr (Half) {
    modifiers |= RJ_INTERNAL_ARITH_ALU_HIGH_A;
  }
  check_conversion<Lanes, Half && !Stochastic ? 1 : 2, 1, 1, true>(
      call, input,
      [](uint64_t a, uint32_t b, uint32_t, uint32_t old, uint64_t flags, uint32_t mode) {
        // MI455X FP16 sources (except raw E5M3) honor FP16_OVFL and the FP16 input flush.
        const bool gfx1250_half =
            Arch == 1250 && Half && (Bf8 || !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP));
        if constexpr (Half) {
          auto widen = [&](uint16_t half) {
            if (gfx1250_half && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) &&
                !(half & 0x7c00)) {
              half &= 0x8000;
            }
            return std::bit_cast<uint32_t>(f16_value(half));
          };
          if constexpr (!Stochastic) {
            b = widen(uint16_t(a >> 16));
            mode = (mode & ~(RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B)) |
                   ((mode & RJ_INTERNAL_ARITH_ALU_ABS_A) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0) |
                   ((mode & RJ_INTERNAL_ARITH_ALU_NEG_A) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0);
          }
          int shift = Stochastic && (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 16 : 0;
          a = widen(uint16_t(a >> shift));
        }
        return fp8_narrow_result((Stochastic ? 2 : 0) + (Bf8 ? 1 : 0), uint32_t(a), b, old, mode,
                                 (!Half || gfx1250_half) && (flags & RJ_INTERNAL_ARITH_FP16_OVFL),
                                 Arch, Half,
                                 (Arch == 950 || Arch == 942) && !Half &&
                                     (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS));
      },
      conversion_bits, modifiers, true,
      (Arch == 12 && !Half) || (Arch == 1250 && Half) ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS
      : (Arch == 950 || Arch == 942) && !Half         ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                                      : 0,
      /*separately_tested_modifiers=*/clamp_tested_separately, /*status_free=*/true,
      /*status_noop_exact=*/false, /*reports_status=*/Arch == 12 && !Half);
}

} // namespace

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtPkFp8F32W32, Arithmetic) {
  check_fp8_narrow<32, false, false>(rj_internal_arith_v_cvt_pk_fp8_f32_w32);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtPkBf8F32W32, Arithmetic) {
  check_fp8_narrow<32, false, true>(rj_internal_arith_v_cvt_pk_bf8_f32_w32);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtSrFp8F32W32, Arithmetic) {
  check_fp8_narrow<32, true, false>(rj_internal_arith_v_cvt_sr_fp8_f32_w32);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtSrBf8F32W32, Arithmetic) {
  check_fp8_narrow<32, true, true>(rj_internal_arith_v_cvt_sr_bf8_f32_w32);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtPkFp8F32W64, Arithmetic) {
  check_fp8_narrow<64, false, false>(rj_internal_arith_v_cvt_pk_fp8_f32_w64);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtPkBf8F32W64, Arithmetic) {
  check_fp8_narrow<64, false, true>(rj_internal_arith_v_cvt_pk_bf8_f32_w64);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtSrFp8F32W64, Arithmetic) {
  check_fp8_narrow<64, true, false>(rj_internal_arith_v_cvt_sr_fp8_f32_w64);
}

// Check FP8/BF8 narrowing, packing, and destination preservation.
TEST(ConversionCvtSrBf8F32W64, Arithmetic) {
  check_fp8_narrow<64, true, true>(rj_internal_arith_v_cvt_sr_bf8_f32_w64);
}

TEST(ConversionCvtPkFp8F32W32Gfx942, Arithmetic) {
  check_fp8_narrow<32, false, false, 942>(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx942);
}

TEST(ConversionCvtPkFp8F32W64Gfx942, Arithmetic) {
  check_fp8_narrow<64, false, false, 942>(rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx942);
}

TEST(ConversionCvtSrFp8F32W32Gfx942, Arithmetic) {
  check_fp8_narrow<32, true, false, 942>(rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx942);
}

TEST(ConversionCvtSrFp8F32W64Gfx942, Arithmetic) {
  check_fp8_narrow<64, true, false, 942>(rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx942);
}

TEST(ConversionCvtPkBf8F32W32Gfx942, Arithmetic) {
  check_fp8_narrow<32, false, true, 942>(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx942);
}

TEST(ConversionCvtPkBf8F32W64Gfx942, Arithmetic) {
  check_fp8_narrow<64, false, true, 942>(rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx942);
}

TEST(ConversionCvtSrBf8F32W32Gfx942, Arithmetic) {
  check_fp8_narrow<32, true, true, 942>(rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx942);
}

TEST(ConversionCvtSrBf8F32W64Gfx942, Arithmetic) {
  check_fp8_narrow<64, true, true, 942>(rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx942);
}

// MI300A (gfx942) captures, MODE.FP_DENORM 0x0 (flush) and 0xf (keep): with MODE[7] clear, PK
// flushes inputs below 1 - 2^-(fraction_bits + 2) of the smallest FNUZ normal to 0x00 and SR
// flushes subnormal results to 0x00. SR truncates alignment bits before adding the seed, so values
// far below the smallest subnormal still round up with a large seed.
TEST(ConversionCvtFp8NarrowGfx942, TinyResultWitnesses) {
  using namespace rocjitsu::arith::test;
  struct Row {
    uint32_t a, b, flushed[4], kept[4]; // pk_fp8, pk_bf8, sr_fp8, sr_bf8
  };
  // clang-format off
  const Row rows[] = {
      {0x3bf7ffffU, 0x37efffffU, {0x0000U, 0x0024U, 0x00U, 0x23U}, {0x0008U, 0x0424U, 0x07U, 0x23U}},
      {0x3bf80000U, 0x37f00000U, {0x0008U, 0x0424U, 0x00U, 0x23U}, {0x0008U, 0x0424U, 0x07U, 0x23U}},
      {0xbbf7ffffU, 0xb7efffffU, {0x0000U, 0x00a4U, 0x88U, 0xa4U}, {0x0088U, 0x84a4U, 0x88U, 0xa4U}},
      {0x3b800000U, 0x37800000U, {0x0000U, 0x0020U, 0x00U, 0x20U}, {0x0004U, 0x0220U, 0x04U, 0x20U}},
      {0x3bffffffU, 0x00000000U, {0x0008U, 0x0024U, 0x00U, 0x23U}, {0x0008U, 0x0024U, 0x07U, 0x23U}},
      {0x3bffffffU, 0xffffffffU, {0x8008U, 0x8024U, 0x08U, 0x24U}, {0x8008U, 0x8024U, 0x08U, 0x24U}},
      {0x384b85fdU, 0xffffffffU, {0x8000U, 0x8006U, 0x00U, 0x07U}, {0x8000U, 0x8006U, 0x01U, 0x07U}},
      {0xb68225b0U, 0xfffffffdU, {0x8000U, 0x8000U, 0x00U, 0x00U}, {0x8000U, 0x8081U, 0x81U, 0x81U}},
      {0x2f07ace8U, 0xffffffd0U, {0x8000U, 0x8000U, 0x00U, 0x00U}, {0x8000U, 0x8000U, 0x00U, 0x01U}},
      {0xaf964e23U, 0xfffffffaU, {0x8000U, 0x8000U, 0x00U, 0x00U}, {0x8000U, 0x8000U, 0x00U, 0x81U}},
      {0x3a000000U, 0x80000000U, {0x0000U, 0x0014U, 0x00U, 0x14U}, {0x0000U, 0x0014U, 0x01U, 0x14U}},
  };
  // clang-format on
  using Entry =
      int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *, const uint32_t *);
  const Entry entries[] = {
      rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx942, rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx942,
      rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx942, rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx942};
  const int count = int(sizeof(rows) / sizeof(rows[0]));
  for (uint64_t cpu : supported_cpu_levels()) {
    for (bool flush : {true, false}) {
      for (int op = 0; op < 4; ++op) {
        Registers<3, 32> r;
        for (int lane = 0; lane < count; ++lane) {
          r.v[0][lane] = rows[lane].a;
          r.v[1][lane] = rows[lane].b;
          r.v[2][lane] = 0;
        }
        uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                         (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
        ASSERT_EQ(entries[op](flags, (1U << count) - 1, 0, r.v[2], r.v[0], r.v[1]),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < count; ++lane) {
          EXPECT_EQ(r.v[2][lane], flush ? rows[lane].flushed[op] : rows[lane].kept[op])
              << "cpu " << cpu << " op " << op << " flush " << flush << " a 0x" << std::hex
              << rows[lane].a << " b 0x" << rows[lane].b;
        }
      }
    }
  }
}

TEST(ConversionCvtPkFp8F32W32Gfx950, Arithmetic) {
  check_fp8_narrow<32, false, false, 950>(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx950);
}

TEST(ConversionCvtPkFp8F32W64Gfx950, Arithmetic) {
  check_fp8_narrow<64, false, false, 950>(rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx950);
}

TEST(ConversionCvtSrFp8F32W32Gfx950, Arithmetic) {
  check_fp8_narrow<32, true, false, 950>(rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx950);
}

TEST(ConversionCvtSrFp8F32W64Gfx950, Arithmetic) {
  check_fp8_narrow<64, true, false, 950>(rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx950);
}

TEST(ConversionCvtPkBf8F32W32Gfx950, Arithmetic) {
  check_fp8_narrow<32, false, true, 950>(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx950);
}

TEST(ConversionCvtPkBf8F32W64Gfx950, Arithmetic) {
  check_fp8_narrow<64, false, true, 950>(rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx950);
}

TEST(ConversionCvtSrBf8F32W32Gfx950, Arithmetic) {
  check_fp8_narrow<32, true, true, 950>(rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx950);
}

TEST(ConversionCvtSrBf8F32W64Gfx950, Arithmetic) {
  check_fp8_narrow<64, true, true, 950>(rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx950);
}

TEST(ConversionCvtPkFp8F32W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, false, false, 1250>(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx1250);
}

TEST(ConversionCvtPkFp8F32W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, false, false, 1250>(rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx1250);
}

TEST(ConversionCvtSrFp8F32W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, true, false, 1250>(rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx1250);
}

TEST(ConversionCvtSrFp8F32W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, true, false, 1250>(rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx1250);
}

TEST(ConversionCvtPkBf8F32W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, false, true, 1250>(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx1250);
}

TEST(ConversionCvtPkBf8F32W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, false, true, 1250>(rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx1250);
}

TEST(ConversionCvtSrBf8F32W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, true, true, 1250>(rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx1250);
}

TEST(ConversionCvtSrBf8F32W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, true, true, 1250>(rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx1250);
}

TEST(ConversionCvtPkFp8F16W32, Arithmetic) {
  check_fp8_narrow<32, false, false, 1250, true>(rj_internal_arith_v_cvt_pk_fp8_f16_w32);
}

TEST(ConversionCvtPkFp8F16W64, Arithmetic) {
  check_fp8_narrow<64, false, false, 1250, true>(rj_internal_arith_v_cvt_pk_fp8_f16_w64);
}

TEST(ConversionCvtSrFp8F16W32, Arithmetic) {
  check_fp8_narrow<32, true, false, 1250, true>(rj_internal_arith_v_cvt_sr_fp8_f16_w32);
}

TEST(ConversionCvtSrFp8F16W64, Arithmetic) {
  check_fp8_narrow<64, true, false, 1250, true>(rj_internal_arith_v_cvt_sr_fp8_f16_w64);
}

TEST(ConversionCvtPkBf8F16W32, Arithmetic) {
  check_fp8_narrow<32, false, true, 1250, true>(rj_internal_arith_v_cvt_pk_bf8_f16_w32);
}

TEST(ConversionCvtPkBf8F16W64, Arithmetic) {
  check_fp8_narrow<64, false, true, 1250, true>(rj_internal_arith_v_cvt_pk_bf8_f16_w64);
}

TEST(ConversionCvtSrBf8F16W32, Arithmetic) {
  check_fp8_narrow<32, true, true, 1250, true>(rj_internal_arith_v_cvt_sr_bf8_f16_w32);
}

TEST(ConversionCvtSrBf8F16W64, Arithmetic) {
  check_fp8_narrow<64, true, true, 1250, true>(rj_internal_arith_v_cvt_sr_bf8_f16_w64);
}

TEST(ConversionCvtPkFp8F16W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, false, false, 1250, true>(rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250);
}

TEST(ConversionCvtPkFp8F16W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, false, false, 1250, true>(rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250);
}

TEST(ConversionCvtSrFp8F16W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, true, false, 1250, true>(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250);
}

TEST(ConversionCvtSrFp8F16W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, true, false, 1250, true>(rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250);
}

TEST(ConversionCvtPkBf8F16W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, false, true, 1250, true>(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250);
}

TEST(ConversionCvtPkBf8F16W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, false, true, 1250, true>(rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250);
}

TEST(ConversionCvtSrBf8F16W32Gfx1250, Arithmetic) {
  check_fp8_narrow<32, true, true, 1250, true>(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250);
}

TEST(ConversionCvtSrBf8F16W64Gfx1250, Arithmetic) {
  check_fp8_narrow<64, true, true, 1250, true>(rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250);
}

// MI455X (gfx1250) captures: corpus_8192 and gpu0_valu lanes, mode 2. FP16_OVFL saturates
// infinities (FP8 0x7e, BF8 0x7b); FP16 NaNs give 0xff / 0xfe; FP16 subnormal sources flush when
// MODE.FP_DENORM_16_64[0] is clear (d00 vs d11); FP16 SR uses only the seed's top bits. The
// unsuffixed FP16 entries must match too.
TEST(ConversionCvtFp8NarrowGfx1250, HardwareWitnesses) {
  // Fill every lane with one captured row and check both wave sizes and strict modes at every CPU
  // level.
  auto check = [](auto w32, auto w64, uint64_t guest, uint32_t a_bits, uint32_t b_bits,
                  uint32_t old, uint32_t hw) {
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
        SCOPED_TRACE(::testing::Message()
                     << cpu << '/' << semantics << std::hex << " a=" << a_bits << " b=" << b_bits);
        const uint64_t flags = cpu | semantics | guest;
        uint32_t a[64], b[64], d[64];
        auto call = [&](auto entry, auto exec_mask) {
          if constexpr (std::is_invocable_v<decltype(entry), uint64_t, decltype(exec_mask),
                                            uint64_t, uint32_t *, const uint32_t *,
                                            const uint32_t *>) {
            return entry(flags, exec_mask, 0, d, a, b);
          } else {
            return entry(flags, exec_mask, 0, d, a);
          }
        };
        for (int lanes : {32, 64}) {
          for (int lane = 0; lane < 64; ++lane) {
            a[lane] = a_bits;
            b[lane] = b_bits;
            d[lane] = old;
          }
          ASSERT_EQ(lanes == 32 ? call(w32, ~0U) : call(w64, ~uint64_t(0)),
                    RJ_INTERNAL_ARITH_SUCCESS);
          for (int lane = 0; lane < lanes; ++lane) {
            EXPECT_EQ(d[lane], hw) << "wave" << lanes << " lane " << std::dec << lane;
          }
        }
      }
    }
  };
  auto check_f16 = [&](auto w32, auto w64, auto unsuffixed32, auto unsuffixed64, uint64_t guest,
                       uint32_t a_bits, uint32_t b_bits, uint32_t old, uint32_t hw) {
    check(w32, w64, guest, a_bits, b_bits, old, hw);
    check(unsuffixed32, unsuffixed64, guest, a_bits, b_bits, old, hw);
  };
  constexpr uint64_t ovfl = RJ_INTERNAL_ARITH_FP16_OVFL,
                     flush = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  // FP32 sources: infinities pass without FP16_OVFL and saturate with it.
  check(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx1250, 0, 0x7f800000U, 0xff800000U, 0,
        0x0000ff7fU);
  check(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx1250, ovfl, 0x7f800000U, 0xff800000U, 0,
        0x0000fe7eU);
  // MI300X FNUZ keeps its NaN for both infinities under FP16_OVFL, unlike MI455X above.
  check(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx942,
        rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx942, ovfl, 0x7f800000U, 0xff800000U, 0,
        0x00008080U);
  check(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx1250, 0, 0x7f800000U, 0xff800000U, 0,
        0x0000fc7cU);
  check(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx1250, ovfl, 0x7f800000U, 0xff800000U, 0,
        0x0000fb7bU);
  check(rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx1250, ovfl, 0x7f800000U, 0, 0x3f800000U,
        0x3f80007eU);
  check(rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx1250, ovfl, 0x7f800000U, 0, 0x3f800000U,
        0x3f80007bU);
  // FP16 NaNs become the negative canonical code.
  check_f16(rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_fp8_f16_w32,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64, 0, 0x00007c01U, 0, 0, 0x000000ffU);
  check_f16(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_bf8_f16_w32,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64, 0, 0x0000fc05U, 0, 0, 0x000000feU);
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, 0, 0x00007e01U, 0x00007c02U, 0, 0x000000ffU);
  check_f16(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_bf8_f16_w32,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64, 0, 0x00007c01U, 0x00003c00U, 0, 0x000000feU);
  // FP16 infinities saturate under FP16_OVFL.
  check_f16(rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_fp8_f16_w32,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64, 0, 0x7c00fc00U, 0, 0, 0x00007fffU);
  check_f16(rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_fp8_f16_w32,
            rj_internal_arith_v_cvt_pk_fp8_f16_w64, ovfl, 0x7c00fc00U, 0, 0, 0x00007efeU);
  check_f16(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_bf8_f16_w32,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64, ovfl, 0x7c00fc00U, 0, 0, 0x00007bfbU);
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, ovfl, 0x7c00fc00U, 0xfc007c00U, 0, 0x000000feU);
  check_f16(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_bf8_f16_w32,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64, ovfl, 0x7c00fc00U, 0xfc007c00U, 0, 0x000000fbU);
  // FP16 subnormal sources: MODE d11 keeps them, d00 flushes them.
  check_f16(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_bf8_f16_w32,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64, 0, 0x000003ffU, 0, 0, 0x00000004U);
  check_f16(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_pk_bf8_f16_w32,
            rj_internal_arith_v_cvt_pk_bf8_f16_w64, flush, 0x000003ffU, 0, 0, 0);
  check_f16(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_bf8_f16_w32,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64, 0, 0x000003ffU, 0x00003c00U, 0, 0x00000003U);
  check_f16(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_bf8_f16_w32,
            rj_internal_arith_v_cvt_sr_bf8_f16_w64, flush, 0x000003ffU, 0x00003c00U, 0, 0);
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, 0, 0x7bff03ffU, 0xfbff3800U, 0x40008000U,
            0x40008001U);
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, flush, 0x7bff03ffU, 0xfbff3800U, 0x40008000U,
            0x40008000U);
  // FP16 SR adds only the seed's top 7 bits for FP8; the full seed would round this up to 0x01.
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, 0, 0xcde8012eU, 0xfdcb904aU, 0xda2ec0b9U,
            0xda2ec000U);
  // Seed bit 24 alone is below the S1[31:25] mask: FP16 0x23ff is 7.996 FP8 subnormal units, so it
  // truncates to 0x07; an eight-bit mask would round it up to 0x08. No capture isolates bit 24.
  check_f16(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, rj_internal_arith_v_cvt_sr_fp8_f16_w32,
            rj_internal_arith_v_cvt_sr_fp8_f16_w64, 0, 0x000023ffU, 0x01000000U, 0, 0x00000007U);
}

// No MI455X capture sets CLAMP on FP8/BF8 narrowing (all witnesses above have it clear), so both
// strict modes refuse it before writing D, on PK and SR, FP16 and FP32 sources, and both entry
// sets. Looser modes keep the inherited model: FP8 narrows to unsigned E5M3, ignoring ABS/NEG and,
// for FP16 sources, FP16_OVFL and the input flush; BF8 ignores CLAMP.
TEST(ConversionCvtFp8NarrowGfx1250, ClampRefusedInStrictModes) {
  uint32_t a[64], b[64], d[64];
  auto run = [&](auto entry, auto exec_mask, uint64_t flags, uint64_t mode) {
    if constexpr (std::is_invocable_v<decltype(entry), uint64_t, decltype(exec_mask), uint64_t,
                                      uint32_t *, const uint32_t *, const uint32_t *>) {
      return entry(flags, exec_mask, mode, d, a, b);
    } else {
      return entry(flags, exec_mask, mode, d, a);
    }
  };
  // op follows fp8_narrow_result: bit 0 selects BF8, bit 1 SR.
  auto check = [&](auto w32, auto w64, int op, bool half) {
    const bool sr = op >= 2, bf8 = op & 1;
    const uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A |
                               (sr ? RJ_INTERNAL_ARITH_CVT_BYTE_2 : RJ_INTERNAL_ARITH_ALU_HIGH_D);
    const uint64_t guests[] = {
        0, RJ_INTERNAL_ARITH_FP16_OVFL, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
        RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP16_OVFL};
    for (uint64_t cpu : supported_cpu_levels()) {
      for (uint64_t semantics : semantics_modes()) {
        // FP32 sources accept no input-flush flag.
        for (uint64_t guest : std::span<const uint64_t>(guests, half ? 4 : 2)) {
          const uint64_t flags = cpu | semantics | guest;
          const bool refused = semantics >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
          SCOPED_TRACE(::testing::Message()
                       << op << '/' << half << '/' << cpu << '/' << semantics << '/' << guest);
          for (int batch = 0; batch < 16; ++batch) {
            for (int lane = 0; lane < 64; ++lane) {
              uint32_t i = uint32_t(batch * 64 + lane);
              uint32_t low = i * 61 % 65536, high = low ^ 0x83ffU;
              a[lane] = half ? low | (high << 16) : (0x9e3779b9U * (i + 1)) ^ (i << 23);
              // FP16 0x03ff is a subnormal; FP8 E5M3 keeps it (0x08) even under the input flush.
              a[lane] = half && i == 0 ? 0x000003ffU : a[lane];
              b[lane] = 0x85ebca6bU * (i + 7);
              d[lane] = 0xa5a5a5a5U ^ i;
            }
            for (int lanes : {32, 64}) {
              uint32_t old[64], want[64];
              for (int lane = 0; lane < 64; ++lane) {
                old[lane] = want[lane] = d[lane];
              }
              if (!refused && bf8) {
                // BF8 ignores CLAMP: the CLAMP-clear call gives the expected bytes.
                ASSERT_EQ(lanes == 32 ? run(w32, ~0U, flags, modifiers)
                                      : run(w64, ~uint64_t(0), flags, modifiers),
                          RJ_INTERNAL_ARITH_SUCCESS);
                for (int lane = 0; lane < 64; ++lane) {
                  want[lane] = d[lane];
                  d[lane] = old[lane];
                }
              } else if (!refused) {
                for (int lane = 0; lane < lanes; ++lane) {
                  uint32_t x = a[lane], y = sr ? b[lane] : 0;
                  if (half) {
                    y = sr ? y : std::bit_cast<uint32_t>(f16_value(uint16_t(x >> 16)));
                    x = std::bit_cast<uint32_t>(f16_value(uint16_t(x)));
                  } else if (!sr) {
                    y = b[lane];
                  }
                  want[lane] = fp8_narrow_result(
                      op, x, y, old[lane], modifiers | RJ_INTERNAL_ARITH_ALU_CLAMP,
                      !half && (guest & RJ_INTERNAL_ARITH_FP16_OVFL), 1250, half);
                }
              }
              ASSERT_EQ(lanes == 32 ? run(w32, ~0U, flags, modifiers | RJ_INTERNAL_ARITH_ALU_CLAMP)
                                    : run(w64, ~uint64_t(0), flags,
                                          modifiers | RJ_INTERNAL_ARITH_ALU_CLAMP),
                        refused ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS
                                : RJ_INTERNAL_ARITH_SUCCESS);
              for (int lane = 0; lane < 64; ++lane) {
                EXPECT_EQ(d[lane], want[lane]) << "wave" << lanes << " lane " << lane;
              }
              if (!refused && half && !bf8 && batch == 0 && !sr) {
                EXPECT_EQ((d[0] >> 16) & 0xffU, 0x08U);
              }
            }
          }
        }
      }
    }
  };
  check(rj_internal_arith_v_cvt_pk_fp8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx1250, 0, false);
  check(rj_internal_arith_v_cvt_pk_bf8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx1250, 1, false);
  check(rj_internal_arith_v_cvt_sr_fp8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx1250, 2, false);
  check(rj_internal_arith_v_cvt_sr_bf8_f32_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx1250, 3, false);
  check(rj_internal_arith_v_cvt_pk_fp8_f16_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_fp8_f16_w64_gfx1250, 0, true);
  check(rj_internal_arith_v_cvt_pk_bf8_f16_w32_gfx1250,
        rj_internal_arith_v_cvt_pk_bf8_f16_w64_gfx1250, 1, true);
  check(rj_internal_arith_v_cvt_sr_fp8_f16_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_fp8_f16_w64_gfx1250, 2, true);
  check(rj_internal_arith_v_cvt_sr_bf8_f16_w32_gfx1250,
        rj_internal_arith_v_cvt_sr_bf8_f16_w64_gfx1250, 3, true);
  check(rj_internal_arith_v_cvt_pk_fp8_f16_w32, rj_internal_arith_v_cvt_pk_fp8_f16_w64, 0, true);
  check(rj_internal_arith_v_cvt_pk_bf8_f16_w32, rj_internal_arith_v_cvt_pk_bf8_f16_w64, 1, true);
  check(rj_internal_arith_v_cvt_sr_fp8_f16_w32, rj_internal_arith_v_cvt_sr_fp8_f16_w64, 2, true);
  check(rj_internal_arith_v_cvt_sr_bf8_f16_w32, rj_internal_arith_v_cvt_sr_bf8_f16_w64, 3, true);
}

// gfx1201 hardware-verified status for v_cvt_{pk,sr}_{fp8,bf8}_f32: INV on sNaN, DEN on
// subnormal when FP32 input denormals are preserved; stochastic rounding ignores seed b.
TEST(ConversionCvtFp8NarrowGfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    Registers<3, 32> r;
    uint32_t status = 0x80U;
    // v_cvt_pk_fp8_f32 checks both a and b.
    r.v[0][0] = 0x00000001U;
    r.v[1][0] = 0x7f800001U;
    ASSERT_EQ(rj_internal_arith_v_cvt_pk_fp8_f32_w32(cpu | semantics, 1U, 0, r.v[2], r.v[0], r.v[1],
                                                     &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x80U | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);
    // gfx1201 distinguishes signaling NaNs from quiet NaNs and infinities here.
    for (uint32_t other : {0x7fc00001U, 0x7f800000U}) {
      status = 0x80U;
      r.v[1][0] = other;
      ASSERT_EQ(rj_internal_arith_v_cvt_pk_fp8_f32_w32(cpu | semantics, 1U, 0, r.v[2], r.v[0],
                                                       r.v[1], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM);
    }
    r.v[1][0] = 0x7f800001U;

    // Input flush suppresses DEN but keeps INV.
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_cvt_pk_bf8_f32_w32(cpu | semantics |
                                                         RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS,
                                                     1U, 0, r.v[2], r.v[0], r.v[1], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x80U | RJ_INTERNAL_ARITH_EXCEPTION_INVALID);

    // v_cvt_sr_fp8_f32 ignores seed operand b even when its bits look like an sNaN/denormal.
    status = 0x80U;
    r.v[0][0] = 0x3f800000U;
    r.v[1][0] = 0x7f800001U;
    ASSERT_EQ(rj_internal_arith_v_cvt_sr_fp8_f32_w32(cpu | semantics, 1U, 0, r.v[2], r.v[0], r.v[1],
                                                     &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x80U);
  }
}

// PK classifies A and B independently: one exceptional input in either half sets its cause.
TEST(ConversionCvtFp8NarrowGfx12, PackedStatusReadsEachHalf) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t a, b, causes;
  } cases[] = {
      {0x7f800001U, 0x3f800000U, 0x01U},
      {0x3f800000U, 0x7f800001U, 0x01U},
      {0x00000001U, 0x3f800000U, 0x02U},
      {0x3f800000U, 0x00000001U, 0x02U},
  };
  for (auto call :
       {rj_internal_arith_v_cvt_pk_fp8_f32_w32, rj_internal_arith_v_cvt_pk_bf8_f32_w32}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      for (const auto &sample : cases) {
        SCOPED_TRACE(::testing::Message() << std::hex << cpu << ' ' << sample.a << ' ' << sample.b);
        Registers<3, 32> r;
        r.v[0][5] = sample.a;
        r.v[1][5] = sample.b;
        uint32_t status = 0x80U;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 1U << 5,
                       0, r.v[2], r.v[0], r.v[1], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(status, 0x80U | sample.causes);
      }
    }
  }
}

TEST(ConversionCvtFp8NarrowGfx12, ClampSuppressesCausesAndPreservesBytes) {
  using namespace rocjitsu::arith::test;
  for (auto call :
       {rj_internal_arith_v_cvt_pk_fp8_f32_w32, rj_internal_arith_v_cvt_pk_bf8_f32_w32,
        rj_internal_arith_v_cvt_sr_fp8_f32_w32, rj_internal_arith_v_cvt_sr_bf8_f32_w32}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      Registers<4, 32> r;
      r.v[0][0] = 0x7f800001;
      r.v[0][1] = 1;
      r.v[1][0] = 1;
      r.v[1][1] = 0;
      r.v[2][0] = r.v[3][0] = r.v[2][1] = r.v[3][1] = 0x12345678;
      const auto flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t status = 0;
      ASSERT_EQ(call(flags, 3, 0, r.v[2], r.v[0], r.v[1], &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 3u);
      status = 0x80;
      ASSERT_EQ(call(flags, 3, RJ_INTERNAL_ARITH_ALU_CLAMP, r.v[3], r.v[0], r.v[1], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80u);
      EXPECT_EQ(r.v[2][0], r.v[3][0]);
      EXPECT_EQ(r.v[2][1], r.v[3][1]);
    }
  }
}
