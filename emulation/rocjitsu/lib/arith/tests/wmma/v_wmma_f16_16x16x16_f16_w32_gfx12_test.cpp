// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for v_wmma_f16_16x16x16_f16_w32_gfx12.
// Keeps this instruction's matrix inputs and expected results beside its aliasing and flag
// checks.

#include "common/cpu.h"
#include "common/floating_point.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_wmma.h"
#include "wmma/exact_simd.h"
#include "wmma/helpers.h"
#include <algorithm>
#include <bit>
#include <limits>

#include <gtest/gtest.h>
#include <random>
#include <stdint.h>

namespace {

using Registers = rocjitsu::arith::test::Registers<64, 32>;

} // namespace

// Check matrix results, operand aliases, and instruction-flag contracts across supported CPUs
// and semantics.
TEST(WmmaF16F16W32Gfx12, Arithmetic) {
  std::minstd_rand random;
  uint32_t a[16][16], b[16][16], c[16][16];
  for (int row = 0; row < 16; ++row) {
    for (int k = 0; k < 16; ++k) {
      a[row][k] = rocjitsu::arith::test::random_f16_bits(random);
    }
  }
  for (int k = 0; k < 16; ++k) {
    for (int col = 0; col < 16; ++col) {
      b[k][col] = rocjitsu::arith::test::random_f16_bits(random);
    }
  }
  for (int row = 0; row < 16; ++row) {
    for (int col = 0; col < 16; ++col) {
      c[row][col] = rocjitsu::arith::test::random_f16_bits(random);
    }
  }
  // One NaN and one infinity per logical operand where the format has Inf.
  a[1][2] = rocjitsu::arith::test::kF16QuietNaNBits;
  a[3][4] = rocjitsu::arith::test::kF16PositiveInfinityBits;
  b[6][5] = rocjitsu::arith::test::kF16QuietNaNBits;
  b[8][7] = rocjitsu::arith::test::kF16PositiveInfinityBits;
  c[9][10] = rocjitsu::arith::test::kF16QuietNaNBits;
  c[11][12] = rocjitsu::arith::test::kF16PositiveInfinityBits;

  Registers input;
  for (int row = 0; row < 16; ++row) {
    for (int k = 0; k < 16; ++k) {
      rocjitsu::arith::test::set_wmma_gfx12_half<32>(input.v, row, k, a[row][k]);
    }
  }
  for (int k = 0; k < 16; ++k) {
    for (int col = 0; col < 16; ++col) {
      rocjitsu::arith::test::set_wmma_gfx12_half<32>(input.v + 4, col, k, b[k][col]);
    }
  }
  // C/D layout: register and lane select a row/column; packed gfx12
  // stores adjacent rows in halves, while gfx11 OPSEL preserves the other half.
  for (int row = 0; row < 16; ++row) {
    for (int col = 0; col < 16; ++col) {
      auto &word = input.v[8 + ((row % 8) / 2)][col + 16 * (row / 8)];
      int shift = 16 * ((row % 8) % 2);
      word = (word & ~(0xffffU << shift)) | (c[row][col] << shift);
    }
  }

  // Goldens from rocjitsu's gfx12_dot4_packed16 model, using logical matrices
  // independently of VGPR packing. Exact comparisons include NaN sign and payload.
  constexpr float factor_nan = std::bit_cast<float>(0xffc7a000U);
  constexpr float invalid_product_nan = std::bit_cast<float>(0xffc00000U);
  constexpr float accumulator_nan = std::bit_cast<float>(0x7fc02000U);
  constexpr float inf = std::numeric_limits<float>::infinity();
  // clang-format off
  const float golden[16][16] = {
      {-0x1.668p+1f, -0x1.7b4p-1f, -0x1.064p-1f,  -0x1.38p-1f,   0x1.38p+0f, factor_nan, -0x1.9d4p+2f,   inf,  -0x1.5bp+2f,  0x1.39cp-4f,  -0x1.88p+0f, -0x1.4e8p+1f, -0x1.134p+1f,   0x1.43p+0f,  0x1.328p+2f,   -0x1.3p-1f},
      {       factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan, factor_nan,        factor_nan, factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan,        factor_nan},
      { 0x1.09cp+0f, -0x1.97cp+0f, -0x1.f4cp+1f,   0x1.0fp+2f,   0x1.31p+1f, factor_nan,  -0x1.3ep+0f,  -inf,   0x1.0ep-1f,  0x1.714p-2f, -0x1.32cp+0f,  0x1.3c4p+0f,  0x1.064p-1f,   0x1.01p-1f, -0x1.014p+2f, -0x1.914p-1f},
      {        -inf,          inf,          inf,         -inf,          inf, factor_nan,         -inf, invalid_product_nan,         -inf,         -inf,         -inf,          inf,         -inf,          inf,         -inf,          inf},
      {-0x1.4e4p+0f,  -0x1.33p+1f,  -0x1.a3p+0f,  -0x1.3fp+2f,  0x1.37cp+0f, factor_nan,  -0x1.9dp+0f,  -inf, -0x1.358p-1f, -0x1.1c8p-1f,   0x1.fap+1f,   0x1.5fp-4f,   0x1.8ap+0f,  0x1.7a4p-4f, -0x1.f2cp-6f,  0x1.3dcp+0f},
      { 0x1.878p+1f, -0x1.bbcp+0f,  0x1.92cp+2f,  0x1.e08p+1f, -0x1.b68p+1f, factor_nan,   0x1.72p+0f,   inf,  0x1.d0cp+1f,  0x1.b3cp+1f, -0x1.3bcp+1f,  -0x1.e6p+0f, -0x1.818p+1f, -0x1.1d4p+2f,  0x1.694p-2f, -0x1.e14p-2f},
      { 0x1.468p+0f,  0x1.a2cp+0f,  -0x1.f5p+1f,  0x1.a3cp-1f,   0x1.39p+1f, factor_nan, -0x1.12cp-1f,  -inf,  0x1.4f8p-3f, -0x1.6f4p+1f, -0x1.134p+1f,  -0x1.fbp-4f, -0x1.15cp+1f, -0x1.f6cp+0f,  -0x1.0bp-1f,  0x1.89cp-1f},
      { 0x1.1c4p-2f,  0x1.ad4p+1f,  0x1.444p-1f,  0x1.308p-2f,  0x1.634p+1f, factor_nan,   0x1.29p+2f,   inf,  0x1.b28p+0f,   0x1.02p+1f, -0x1.e68p-4f,  0x1.5a4p-1f,  0x1.524p+2f,  0x1.53cp+1f, -0x1.008p+1f,  0x1.a54p+0f},
      {  0x1.a7p+0f,  0x1.324p+1f,   0x1.f2p-2f,  0x1.8c8p-3f, -0x1.98cp+0f, factor_nan, -0x1.d7cp-1f,  -inf,  0x1.0f8p-1f,  0x1.78cp-2f,  -0x1.a3p+0f, -0x1.03cp+0f, -0x1.414p+2f,  -0x1.65p+1f,  0x1.138p+1f,   0x1.09p+1f},
      {-0x1.d9cp+2f, -0x1.278p+1f,  -0x1.81p+2f,  0x1.104p-1f,  0x1.714p+1f, factor_nan, -0x1.cb4p+2f,  -inf, -0x1.6ecp+1f,  0x1.dc8p-2f,        accumulator_nan,  -0x1.88p-2f,  -0x1.b8p+2f,  0x1.23cp-3f,   0x1.33p+2f,  -0x1.ecp+2f},
      {-0x1.7b4p+2f,  0x1.8ccp+0f, -0x1.3f8p+1f,  -0x1.44p+0f, -0x1.5bcp-1f, factor_nan, -0x1.2ecp+1f,  -inf,  0x1.3a8p+0f, -0x1.5b4p+0f, -0x1.70cp+2f,  -0x1.1dp+1f, -0x1.6a4p-1f,  0x1.d08p+1f, -0x1.80cp+2f,  0x1.338p-1f},
      {  0x1.f8p+0f, -0x1.ef4p+1f,  0x1.6dcp+0f, -0x1.ca4p-2f,  0x1.f58p-4f, factor_nan,  0x1.188p+1f,   inf, -0x1.f2cp+0f, -0x1.ec4p-2f, -0x1.c98p+0f,  0x1.99cp+0f,          inf,  0x1.28cp+2f,  0x1.1fcp-2f, -0x1.24cp-1f},
      { -0x1.28p+1f,  0x1.a04p+1f,  0x1.6ecp+1f, -0x1.7e4p-2f, -0x1.60cp+0f, factor_nan,  -0x1.aep+1f,  -inf, -0x1.5ecp-3f,  0x1.008p-1f,  -0x1.02p+1f,  0x1.adcp+0f, -0x1.a98p+1f,  -0x1.13p+1f, -0x1.478p+1f,   0x1.04p+2f},
      { 0x1.c1cp+2f, -0x1.f14p+0f, -0x1.19cp-1f,  0x1.5e4p+0f,  -0x1.46p+2f, factor_nan,   0x1.79p+1f,   inf,   0x1.cep+1f, -0x1.c08p+0f,   0x1.7dp+0f, -0x1.13cp+0f,  0x1.d68p-2f, -0x1.0acp+1f,  0x1.f7cp+1f,  0x1.35cp+0f},
      {-0x1.ea8p+0f,  0x1.444p+3f, -0x1.374p+2f, -0x1.028p-1f,  0x1.3acp-1f, factor_nan,  -0x1.42p+0f,   inf,   0x1.06p+1f, -0x1.af8p-2f,  0x1.898p+0f, -0x1.1d4p+2f, -0x1.56cp+2f, -0x1.3c8p+2f,  0x1.82cp+0f, -0x1.04cp+2f},
      { 0x1.1ecp+2f,  0x1.db4p+1f, -0x1.314p-2f, -0x1.9acp-1f,  0x1.be4p+0f, factor_nan, -0x1.85cp-3f,   inf, -0x1.154p-2f, -0x1.058p+1f, -0x1.5e4p+2f, -0x1.facp-1f,  0x1.a78p-2f,  0x1.93cp+1f,  -0x1.c8p+1f,  0x1.50cp+0f},
  };
  // clang-format on

  rocjitsu::arith::test::expect_matrix_invalid_flags(
      rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12, input, 13, 0, 4, 8,
      rocjitsu::arith::test::kFloatingWmmaModifiers);

  // A occupies 4 registers, B 4, C/D 4. Reuse the same arithmetic
  // data for overlapping and disjoint destination ranges.
  const uint64_t modes[] = {0};
  const auto cpu_levels = rocjitsu::arith::test::supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (uint64_t mode : modes) {
        for (int aliasing_offset : {0, 2, 4, 6, 8, 13}) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << '/' << semantics << '/' << mode << '/' << aliasing_offset);
          Registers r = input;
          ASSERT_EQ(rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12(
                        cpu | semantics, mode, r.v + aliasing_offset, r.v, r.v + 4, r.v + 8),
                    RJ_INTERNAL_ARITH_SUCCESS);
          for (int row = 0; row < 16; ++row) {
            for (int col = 0; col < 16; ++col) {
              uint32_t actual = r.v[aliasing_offset + ((row % 8) / 2)][col + 16 * (row / 8)];
              float value =
                  rocjitsu::arith::test::f16_value(uint16_t(actual >> (16 * ((row % 8) % 2))));
              if (semantics != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE) {
                EXPECT_EQ(std::bit_cast<uint32_t>(value),
                          std::bit_cast<uint32_t>(golden[row][col]));
              } else {
                float reference =
                    rocjitsu::arith::test::loose_half_matrix_element<false>(a, b, c, row, col);
                rocjitsu::arith::test::expect_f32(std::bit_cast<uint32_t>(value), reference,
                                                  semantics, /*atol=*/2e-5,
                                                  /*rtol=*/0.001);
              }
            }
          }
          r.expect_preserved(input, aliasing_offset, 4);
        }
      }
    }
  }
  rocjitsu::arith::test::expect_matrix_modifiers<false, 32, false, true>(
      rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12);
  rocjitsu::arith::test::expect_wmma_fixed_controls<false, 32, false, true>(
      rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12);
  rocjitsu::arith::test::expect_packed_wmma_capture<false, 32, false>(
      rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12);
  rocjitsu::arith::test::expect_wmma_exact_simd<false, 32, false, true>(
      rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12);
}

// Check ties at zero, the normal/subnormal boundary, and between DOT4 stages.
TEST(WmmaF16F16W32Gfx12, ExactPackedHalfway) {
  using rocjitsu::arith::test::set_wmma_gfx12_half;
  Registers r;
  for (int reg = 0; reg < 12; ++reg) {
    std::fill_n(r.v[reg], 32, 0);
  }
  set_wmma_gfx12_half<32>(r.v, 0, 0, 0x3800); // A[0,0] = 1/2.
  set_wmma_gfx12_half<32>(r.v, 0, 8, 0x3800);
  set_wmma_gfx12_half<32>(r.v + 4, 0, 0, 0x0001);
  set_wmma_gfx12_half<32>(r.v + 4, 1, 0, 0x0003);
  set_wmma_gfx12_half<32>(r.v + 4, 2, 0, 0x07ff);
  // Column 3 receives half the least subnormal in each of two separate stages.
  set_wmma_gfx12_half<32>(r.v + 4, 3, 0, 0x0001);
  set_wmma_gfx12_half<32>(r.v + 4, 3, 8, 0x0001);

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    SCOPED_TRACE(cpu);
    ASSERT_EQ(rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 0, r.v + 12,
                  r.v, r.v + 4, r.v + 8),
              RJ_INTERNAL_ARITH_SUCCESS);
    // Row 0 is the low half of D[0]. The four exact ties round to even.
    EXPECT_EQ(uint16_t(r.v[12][0]), 0x0000);
    EXPECT_EQ(uint16_t(r.v[12][1]), 0x0002);
    EXPECT_EQ(uint16_t(r.v[12][2]), 0x0400);
    EXPECT_EQ(uint16_t(r.v[12][3]), 0x0000);
  }
}

// Both DOT4 totals would round to an FP16 midpoint if first rounded to FP32.
TEST(WmmaF16F16W32Gfx12, ExactPackedDoubleRounding) {
  using rocjitsu::arith::test::set_wmma_gfx12_half;
  Registers r;
  for (int reg = 0; reg < 12; ++reg) {
    std::fill_n(r.v[reg], 32, 0);
  }
  set_wmma_gfx12_half<32>(r.v, 0, 0, 0x1000); // 2^-11
  set_wmma_gfx12_half<32>(r.v, 0, 1, 0x0800); // 2^-13
  set_wmma_gfx12_half<32>(r.v + 4, 0, 0, 0x3c00);
  set_wmma_gfx12_half<32>(r.v + 4, 1, 0, 0x3c00);
  set_wmma_gfx12_half<32>(r.v + 4, 0, 1, 0x0800);
  set_wmma_gfx12_half<32>(r.v + 4, 1, 1, 0x8800);
  r.v[8][0] = 0x3c00; // 1
  r.v[8][1] = 0x3c01; // 1 + 2^-10

  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    SCOPED_TRACE(cpu);
    ASSERT_EQ(rj_internal_arith_v_wmma_f16_16x16x16_f16_w32_gfx12(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 0, r.v + 12,
                  r.v, r.v + 4, r.v + 8),
              RJ_INTERNAL_ARITH_SUCCESS);
    // Adding 2^-11 ± 2^-26 puts column 0 just above its midpoint and column 1
    // just below its midpoint. Both round to the same odd FP16 significand.
    EXPECT_EQ(uint16_t(r.v[12][0]), 0x3c01);
    EXPECT_EQ(uint16_t(r.v[12][1]), 0x3c01);
  }
}
