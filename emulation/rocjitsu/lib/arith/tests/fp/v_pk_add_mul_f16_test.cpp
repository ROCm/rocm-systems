// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for packed FP16 addition and multiplication.

#include "common/cpu.h"
#include "common/integer.h"
#include "fp/binary_arithmetic_test.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include <algorithm>
#include <random>

#include <gtest/gtest.h>

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkAddF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32, /*Packed=*/true>(
      rj_arith_v_pk_add_f16_w32_gfx12, [](double x, double y) { return x + y; }, /*gfx12=*/true,
      /*fp_status_supported=*/true,
      {.compatibility_reports_status = true, .full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkAddF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32, /*Packed=*/true>(
      rj_arith_v_pk_add_f16_w32, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkAddF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64, /*Packed=*/true>(
      rj_arith_v_pk_add_f16_w64_gfx12, [](double x, double y) { return x + y; }, /*gfx12=*/true,
      /*fp_status_supported=*/true,
      {.compatibility_reports_status = true, .full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkAddF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64, /*Packed=*/true>(
      rj_arith_v_pk_add_f16_w64, [](double x, double y) { return x + y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkMulF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32, /*Packed=*/true>(
      rj_arith_v_pk_mul_f16_w32_gfx12, [](double x, double y) { return x * y; }, /*gfx12=*/true,
      /*fp_status_supported=*/true,
      {.compatibility_reports_status = true, .full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkMulF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 32, /*Packed=*/true>(
      rj_arith_v_pk_mul_f16_w32, [](double x, double y) { return x * y; }, /*gfx12=*/false);
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkMulF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64, /*Packed=*/true>(
      rj_arith_v_pk_mul_f16_w64_gfx12, [](double x, double y) { return x * y; }, /*gfx12=*/true,
      /*fp_status_supported=*/true,
      {.compatibility_reports_status = true, .full_status_domain = true});
}

// Check arithmetic results, modifiers, masks, aliases, and supported FP status.
TEST(FpPkMulF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_binary_arithmetic<16, 64, /*Packed=*/true>(
      rj_arith_v_pk_mul_f16_w64, [](double x, double y) { return x * y; }, /*gfx12=*/false);
}

// The packed guest path applies flushing and finite-overflow saturation to both halves.
TEST(FpPackedBinaryF16, GuestControls) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call : {rj_arith_v_pk_mul_f16_w32, rj_arith_v_pk_mul_f16_w32_gfx12}) {
      Registers<3, 32> r;
      r.v[0][0] = 0x00010001U;
      r.v[1][0] = 0x3c003c00U;
      ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_LOOSE | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS, 1, 0,
                     r.v + 2, r.v, r.v + 1, nullptr),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(r.v[2][0], 0U);
      r.v[0][0] = 0x7bff7bffU;
      r.v[1][0] = 0x40004000U;
      ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_LOOSE | RJ_ARITH_FP16_OVFL, 1, 0, r.v + 2, r.v,
                     r.v + 1, nullptr),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(r.v[2][0], 0x7bff7bffU);
    }
  }
}

// Packed products judge tininess after rounding like V_MUL_F16: the low half's
// (1 - 2^-11) * 2^-14 flushes although subnormal rounding gives the smallest normal. Expected
// results are a gfx1201 capture in nearest, up, down and zero rounding.
TEST(FpPackedBinaryF16, TinyAfterRounding) {
  using namespace rocjitsu::arith::test;
  const uint32_t flushed[] = {0x43ff0000U, 0x43ff0000U, 0x43ff0000U, 0x43ff0000U};
  const uint32_t kept[] = {0x43ff0400U, 0x43ff0400U, 0x43ff03ffU, 0x43ff03ffU};
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_ARITH_SEMANTICS_LOOSE, RJ_ARITH_SEMANTICS_COMPATIBILITY,
                               RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (unsigned rounding = 0; rounding < 4; ++rounding) {
        for (bool flush : {true, false}) {
          Registers<3, 32> r;
          r.v[0][0] = 0x84003bffU;
          r.v[1][0] = 0xfbff0400U;
          ASSERT_EQ(
              rj_arith_v_pk_mul_f16_w32_gfx12(cpu | semantics | (uint64_t(rounding) << 24) |
                                                  (flush ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0),
                                              1, 0, r.v + 2, r.v, r.v + 1, nullptr),
              RJ_ARITH_SUCCESS);
          EXPECT_EQ(r.v[2][0], flush ? flushed[rounding] : kept[rounding])
              << "rounding " << rounding << " flush " << flush;
        }
      }
    }
  }
}

// gfx11 packed and ordinary FP16 arithmetic retain input sNaNs unless IEEE requests quieting.
TEST(FpPackedBinaryF16, CompatibilityNaNs) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t rounding : {uint64_t{0}, RJ_ARITH_FP_ROUND_ZERO}) {
      for (uint64_t ieee : {uint64_t{0}, RJ_ARITH_FP_IEEE_MODE}) {
        for (auto call : {rj_arith_v_pk_add_f16_w32, rj_arith_v_pk_mul_f16_w32}) {
          Registers<3, 32> r;
          r.v[0][0] = 0x3c003c00U;
          r.v[1][0] = 0x7d017c01U;
          for (uint32_t instruction_flags : {0U, RJ_ARITH_PK_CLAMP}) {
            ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY | rounding | ieee |
                               RJ_ARITH_FP_DX10_CLAMP_OFF,
                           1, instruction_flags, r.v + 2, r.v, r.v + 1, nullptr),
                      RJ_ARITH_SUCCESS);
            EXPECT_EQ(r.v[2][0], ieee ? 0x7f017e01U : 0x7d017c01U);
          }
        }
        for (auto call : {rj_arith_v_add_f16_w32, rj_arith_v_mul_f16_w32}) {
          Registers<3, 32> r;
          r.v[0][0] = 0x3c00U;
          r.v[1][0] = 0x7c01U;
          ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY | rounding | ieee, 1, 0, r.v + 2,
                         r.v, r.v + 1, nullptr),
                    RJ_ARITH_SUCCESS);
          EXPECT_EQ(r.v[2][0] & 0xffffU, ieee ? 0x7e01U : 0x7c01U);
        }
      }
    }
  }
}

namespace {

// One hardware capture: MODE, packed operands and packed result.
struct PackedCapture {
  uint32_t mode, a, b, d;
};

// V_PK_ADD_F16/V_PK_MUL_F16 captures on gfx1100 (W7900) with MODE.IEEE clear: every low-half
// operand class pair in default MODE 0xf0 and in MODE 0x00, where inputs and outputs are flushed;
// FP16_OVFL saturation; and inputs whose result changes with the rounding direction.
const PackedCapture pk_add_ieee0[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000001}, {0xf0, 0xfbff0400, 0x80000000, 0xfbff0400},
    {0xf0, 0x83ff7c00, 0x80000000, 0x83ff7c00}, {0xf0, 0x3e007e00, 0x80000000, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0xb8007c01}, {0xf0, 0x80000000, 0x7e000001, 0x7e000001},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000002}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000401},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007c01}, {0xf0, 0x80000000, 0xfbff0400, 0xfbff0400},
    {0xf0, 0x7e000001, 0xfbff0400, 0x7e000401}, {0xf0, 0xfbff0400, 0xfbff0400, 0xfc000800},
    {0xf0, 0x83ff7c00, 0xfbff0400, 0xfbff7c00}, {0xf0, 0x3e007e00, 0xfbff0400, 0xfbff7e00},
    {0xf0, 0xb8007c01, 0xfbff0400, 0xfbff7c01}, {0xf0, 0x80000000, 0x83ff7c00, 0x83ff7c00},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0xfbff0400, 0x83ff7c00, 0xfbff7c00},
    {0xf0, 0x83ff7c00, 0x83ff7c00, 0x87fe7c00}, {0xf0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0xb8007c01}, {0xf0, 0x80000000, 0x3e007e00, 0x3e007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x3e007e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x42007e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0x3c007c01}, {0xf0, 0x80000000, 0xb8007c01, 0xb8007c01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007c01}, {0xf0, 0xfbff0400, 0xb8007c01, 0xfbff7c01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0xb8007c01}, {0xf0, 0x3e007e00, 0xb8007c01, 0x3c007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0xbc007c01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0xfbff0400, 0x80000000, 0xfbff0400},  {0x0, 0x83ff7c00, 0x80000000, 0x80007c00},
    {0x0, 0x3e007e00, 0x80000000, 0x3e007e00},  {0x0, 0xb8007c01, 0x80000000, 0xb8007c01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000400},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e007c00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007c01},
    {0x0, 0x80000000, 0xfbff0400, 0xfbff0400},  {0x0, 0x7e000001, 0xfbff0400, 0x7e000400},
    {0x0, 0xfbff0400, 0xfbff0400, 0xfc000800},  {0x0, 0x83ff7c00, 0xfbff0400, 0xfbff7c00},
    {0x0, 0x3e007e00, 0xfbff0400, 0xfbff7e00},  {0x0, 0xb8007c01, 0xfbff0400, 0xfbff7c01},
    {0x0, 0x80000000, 0x83ff7c00, 0x80007c00},  {0x0, 0x7e000001, 0x83ff7c00, 0x7e007c00},
    {0x0, 0xfbff0400, 0x83ff7c00, 0xfbff7c00},  {0x0, 0x83ff7c00, 0x83ff7c00, 0x80007c00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0xb8007c01},
    {0x0, 0x80000000, 0x3e007e00, 0x3e007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x3e007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x42007e00},  {0x0, 0xb8007c01, 0x3e007e00, 0x3c007c01},
    {0x0, 0x80000000, 0xb8007c01, 0xb8007c01},  {0x0, 0x7e000001, 0xb8007c01, 0x7e007c01},
    {0x0, 0xfbff0400, 0xb8007c01, 0xfbff7c01},  {0x0, 0x83ff7c00, 0xb8007c01, 0xb8007c01},
    {0x0, 0x3e007e00, 0xb8007c01, 0x3c007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0xbc007c01},
    {0xf0, 0xfbff0400, 0xfbff0400, 0xfc000800}, {0x8000f0, 0xfbff0400, 0xfbff0400, 0xfbff0800},
    {0xf0, 0x57ff7bff, 0x57ff7bff, 0x5bff7c00}, {0x8000f0, 0x57ff7bff, 0x57ff7bff, 0x5bff7bff},
    {0xf0, 0x42003c00, 0x20083ff, 0x42003c00},  {0xf5, 0x42003c00, 0x20083ff, 0x42013c00},
    {0xfa, 0x42003c00, 0x20083ff, 0x42003bff},  {0xff, 0x42003c00, 0x20083ff, 0x42003bff},
    {0xf0, 0x4100bc00, 0x20083ff, 0x4100bc00},  {0xf5, 0x4100bc00, 0x20083ff, 0x4101bc00},
    {0xfa, 0x4100bc00, 0x20083ff, 0x4100bc01},  {0xff, 0x4100bc00, 0x20083ff, 0x4100bc00},
};

// V_PK_ADD_F16/V_PK_MUL_F16 gfx12 captures on gfx1201 (287-instruction corpus): every low-half
// operand class pair in default MODE 0xf0 and in MODE 0x00, where inputs and outputs are flushed;
// FP16_OVFL saturation; and inputs whose result changes with the rounding direction.
const PackedCapture pk_add_gfx12[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000001}, {0xf0, 0xfbff0400, 0x80000000, 0xfbff0400},
    {0xf0, 0x83ff7c00, 0x80000000, 0x83ff7c00}, {0xf0, 0x3e007e00, 0x80000000, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0xb8007e01}, {0xf0, 0x80000000, 0x7e000001, 0x7e000001},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000002}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000401},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007e01}, {0xf0, 0x80000000, 0xfbff0400, 0xfbff0400},
    {0xf0, 0x7e000001, 0xfbff0400, 0x7e000401}, {0xf0, 0xfbff0400, 0xfbff0400, 0xfc000800},
    {0xf0, 0x83ff7c00, 0xfbff0400, 0xfbff7c00}, {0xf0, 0x3e007e00, 0xfbff0400, 0xfbff7e00},
    {0xf0, 0xb8007c01, 0xfbff0400, 0xfbff7e01}, {0xf0, 0x80000000, 0x83ff7c00, 0x83ff7c00},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0xfbff0400, 0x83ff7c00, 0xfbff7c00},
    {0xf0, 0x83ff7c00, 0x83ff7c00, 0x87fe7c00}, {0xf0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0xb8007e01}, {0xf0, 0x80000000, 0x3e007e00, 0x3e007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x3e007e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x42007e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0x3c007e01}, {0xf0, 0x80000000, 0xb8007c01, 0xb8007e01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007e01}, {0xf0, 0xfbff0400, 0xb8007c01, 0xfbff7e01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0xb8007e01}, {0xf0, 0x3e007e00, 0xb8007c01, 0x3c007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0xbc007e01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0xfbff0400, 0x80000000, 0xfbff0400},  {0x0, 0x83ff7c00, 0x80000000, 0x80007c00},
    {0x0, 0x3e007e00, 0x80000000, 0x3e007e00},  {0x0, 0xb8007c01, 0x80000000, 0xb8007e01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000400},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e007c00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007e01},
    {0x0, 0x80000000, 0xfbff0400, 0xfbff0400},  {0x0, 0x7e000001, 0xfbff0400, 0x7e000400},
    {0x0, 0xfbff0400, 0xfbff0400, 0xfc000800},  {0x0, 0x83ff7c00, 0xfbff0400, 0xfbff7c00},
    {0x0, 0x3e007e00, 0xfbff0400, 0xfbff7e00},  {0x0, 0xb8007c01, 0xfbff0400, 0xfbff7e01},
    {0x0, 0x80000000, 0x83ff7c00, 0x80007c00},  {0x0, 0x7e000001, 0x83ff7c00, 0x7e007c00},
    {0x0, 0xfbff0400, 0x83ff7c00, 0xfbff7c00},  {0x0, 0x83ff7c00, 0x83ff7c00, 0x80007c00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0xb8007e01},
    {0x0, 0x80000000, 0x3e007e00, 0x3e007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x3e007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x42007e00},  {0x0, 0xb8007c01, 0x3e007e00, 0x3c007e01},
    {0x0, 0x80000000, 0xb8007c01, 0xb8007e01},  {0x0, 0x7e000001, 0xb8007c01, 0x7e007e01},
    {0x0, 0xfbff0400, 0xb8007c01, 0xfbff7e01},  {0x0, 0x83ff7c00, 0xb8007c01, 0xb8007e01},
    {0x0, 0x3e007e00, 0xb8007c01, 0x3c007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0xbc007e01},
    {0xf0, 0xfbff0400, 0xfbff0400, 0xfc000800}, {0x8000f0, 0xfbff0400, 0xfbff0400, 0xfbff0800},
    {0xf0, 0x57ff7bff, 0x57ff7bff, 0x5bff7c00}, {0x8000f0, 0x57ff7bff, 0x57ff7bff, 0x5bff7bff},
    {0xf0, 0x42003c00, 0x20083ff, 0x42003c00},  {0xf5, 0x42003c00, 0x20083ff, 0x42013c00},
    {0xfa, 0x42003c00, 0x20083ff, 0x42003bff},  {0xff, 0x42003c00, 0x20083ff, 0x42003bff},
    {0xf0, 0x4100bc00, 0x20083ff, 0x4100bc00},  {0xf5, 0x4100bc00, 0x20083ff, 0x4101bc00},
    {0xfa, 0x4100bc00, 0x20083ff, 0x4100bc01},  {0xff, 0x4100bc00, 0x20083ff, 0x4100bc00},
};

const PackedCapture pk_mul_ieee0[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000000}, {0xf0, 0xfbff0400, 0x80000000, 0x0},
    {0xf0, 0x83ff7c00, 0x80000000, 0xfe00},     {0xf0, 0x3e007e00, 0x80000000, 0x80007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0x7c01},     {0xf0, 0x80000000, 0x7e000001, 0x7e000000},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000000}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000000},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007c01}, {0xf0, 0x80000000, 0xfbff0400, 0x0},
    {0xf0, 0x7e000001, 0xfbff0400, 0x7e000000}, {0xf0, 0xfbff0400, 0xfbff0400, 0x7c000000},
    {0xf0, 0x83ff7c00, 0xfbff0400, 0x43fd7c00}, {0xf0, 0x3e007e00, 0xfbff0400, 0xfc007e00},
    {0xf0, 0xb8007c01, 0xfbff0400, 0x77ff7c01}, {0xf0, 0x80000000, 0x83ff7c00, 0xfe00},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0xfbff0400, 0x83ff7c00, 0x43fd7c00},
    {0xf0, 0x83ff7c00, 0x83ff7c00, 0x7c00},     {0xf0, 0x3e007e00, 0x83ff7c00, 0x85fe7e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0x2007c01},  {0xf0, 0x80000000, 0x3e007e00, 0x80007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfc007e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x85fe7e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x40807e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0xba007c01}, {0xf0, 0x80000000, 0xb8007c01, 0x7c01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007c01}, {0xf0, 0xfbff0400, 0xb8007c01, 0x77ff7c01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0x2007c01},  {0xf0, 0x3e007e00, 0xb8007c01, 0xba007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0x34007c01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0xfbff0400, 0x80000000, 0x0},         {0x0, 0x83ff7c00, 0x80000000, 0xfe00},
    {0x0, 0x3e007e00, 0x80000000, 0x80007e00},  {0x0, 0xb8007c01, 0x80000000, 0x7c01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000000},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e00fe00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007c01},
    {0x0, 0x80000000, 0xfbff0400, 0x0},         {0x0, 0x7e000001, 0xfbff0400, 0x7e000000},
    {0x0, 0xfbff0400, 0xfbff0400, 0x7c000000},  {0x0, 0x83ff7c00, 0xfbff0400, 0x7c00},
    {0x0, 0x3e007e00, 0xfbff0400, 0xfc007e00},  {0x0, 0xb8007c01, 0xfbff0400, 0x77ff7c01},
    {0x0, 0x80000000, 0x83ff7c00, 0xfe00},      {0x0, 0x7e000001, 0x83ff7c00, 0x7e00fe00},
    {0x0, 0xfbff0400, 0x83ff7c00, 0x7c00},      {0x0, 0x83ff7c00, 0x83ff7c00, 0x7c00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x80007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0x7c01},
    {0x0, 0x80000000, 0x3e007e00, 0x80007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfc007e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x80007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x40807e00},  {0x0, 0xb8007c01, 0x3e007e00, 0xba007c01},
    {0x0, 0x80000000, 0xb8007c01, 0x7c01},      {0x0, 0x7e000001, 0xb8007c01, 0x7e007c01},
    {0x0, 0xfbff0400, 0xb8007c01, 0x77ff7c01},  {0x0, 0x83ff7c00, 0xb8007c01, 0x7c01},
    {0x0, 0x3e007e00, 0xb8007c01, 0xba007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0x34007c01},
    {0xf0, 0xfbff0400, 0xfbff0400, 0x7c000000}, {0x8000f0, 0xfbff0400, 0xfbff0400, 0x7bff0000},
    {0xf0, 0x42003c00, 0xfbff0400, 0xfc000400}, {0x8000f0, 0x42003c00, 0xfbff0400, 0xfbff0400},
    {0xf0, 0x1003800, 0x20083ff, 0x8200},       {0xf5, 0x1003800, 0x20083ff, 0x181ff},
    {0xfa, 0x1003800, 0x20083ff, 0x8200},       {0xff, 0x1003800, 0x20083ff, 0x81ff},
    {0xf0, 0x14200, 0x20083ff, 0x89fe},         {0xf5, 0x14200, 0x20083ff, 0x189fe},
    {0xfa, 0x14200, 0x20083ff, 0x89ff},         {0xff, 0x14200, 0x20083ff, 0x89fe},
};

const PackedCapture pk_mul_gfx12[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000000}, {0xf0, 0xfbff0400, 0x80000000, 0x0},
    {0xf0, 0x83ff7c00, 0x80000000, 0xfe00},     {0xf0, 0x3e007e00, 0x80000000, 0x80007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0x7e01},     {0xf0, 0x80000000, 0x7e000001, 0x7e000000},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000000}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000000},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007e01}, {0xf0, 0x80000000, 0xfbff0400, 0x0},
    {0xf0, 0x7e000001, 0xfbff0400, 0x7e000000}, {0xf0, 0xfbff0400, 0xfbff0400, 0x7c000000},
    {0xf0, 0x83ff7c00, 0xfbff0400, 0x43fd7c00}, {0xf0, 0x3e007e00, 0xfbff0400, 0xfc007e00},
    {0xf0, 0xb8007c01, 0xfbff0400, 0x77ff7e01}, {0xf0, 0x80000000, 0x83ff7c00, 0xfe00},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0xfbff0400, 0x83ff7c00, 0x43fd7c00},
    {0xf0, 0x83ff7c00, 0x83ff7c00, 0x7c00},     {0xf0, 0x3e007e00, 0x83ff7c00, 0x85fe7e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0x2007e01},  {0xf0, 0x80000000, 0x3e007e00, 0x80007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfc007e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x85fe7e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x40807e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0xba007e01}, {0xf0, 0x80000000, 0xb8007c01, 0x7e01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007e01}, {0xf0, 0xfbff0400, 0xb8007c01, 0x77ff7e01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0x2007e01},  {0xf0, 0x3e007e00, 0xb8007c01, 0xba007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0x34007e01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0xfbff0400, 0x80000000, 0x0},         {0x0, 0x83ff7c00, 0x80000000, 0xfe00},
    {0x0, 0x3e007e00, 0x80000000, 0x80007e00},  {0x0, 0xb8007c01, 0x80000000, 0x7e01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000000},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e00fe00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007e01},
    {0x0, 0x80000000, 0xfbff0400, 0x0},         {0x0, 0x7e000001, 0xfbff0400, 0x7e000000},
    {0x0, 0xfbff0400, 0xfbff0400, 0x7c000000},  {0x0, 0x83ff7c00, 0xfbff0400, 0x7c00},
    {0x0, 0x3e007e00, 0xfbff0400, 0xfc007e00},  {0x0, 0xb8007c01, 0xfbff0400, 0x77ff7e01},
    {0x0, 0x80000000, 0x83ff7c00, 0xfe00},      {0x0, 0x7e000001, 0x83ff7c00, 0x7e00fe00},
    {0x0, 0xfbff0400, 0x83ff7c00, 0x7c00},      {0x0, 0x83ff7c00, 0x83ff7c00, 0x7c00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x80007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0x7e01},
    {0x0, 0x80000000, 0x3e007e00, 0x80007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfc007e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x80007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x40807e00},  {0x0, 0xb8007c01, 0x3e007e00, 0xba007e01},
    {0x0, 0x80000000, 0xb8007c01, 0x7e01},      {0x0, 0x7e000001, 0xb8007c01, 0x7e007e01},
    {0x0, 0xfbff0400, 0xb8007c01, 0x77ff7e01},  {0x0, 0x83ff7c00, 0xb8007c01, 0x7e01},
    {0x0, 0x3e007e00, 0xb8007c01, 0xba007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0x34007e01},
    {0xf0, 0xfbff0400, 0xfbff0400, 0x7c000000}, {0x8000f0, 0xfbff0400, 0xfbff0400, 0x7bff0000},
    {0xf0, 0x42003c00, 0xfbff0400, 0xfc000400}, {0x8000f0, 0x42003c00, 0xfbff0400, 0xfbff0400},
    {0xf0, 0x1003800, 0x20083ff, 0x8200},       {0xf5, 0x1003800, 0x20083ff, 0x181ff},
    {0xfa, 0x1003800, 0x20083ff, 0x8200},       {0xff, 0x1003800, 0x20083ff, 0x81ff},
    {0xf0, 0x14200, 0x20083ff, 0x89fe},         {0xf5, 0x14200, 0x20083ff, 0x189fe},
    {0xfa, 0x14200, 0x20083ff, 0x89ff},         {0xff, 0x14200, 0x20083ff, 0x89fe},
};

// The same operand pairs with MODE.IEEE set, NaN inputs only: IEEE quiets a signaling NaN that
// IEEE clear returns unchanged.
const PackedCapture pk_add_ieee1[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000001}, {0xf0, 0x3e007e00, 0x80000000, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0xb8007e01}, {0xf0, 0x80000000, 0x7e000001, 0x7e000001},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000002}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000401},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007e01}, {0xf0, 0x7e000001, 0xfbff0400, 0x7e000401},
    {0xf0, 0x3e007e00, 0xfbff0400, 0xfbff7e00}, {0xf0, 0xb8007c01, 0xfbff0400, 0xfbff7e01},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0xb8007e01}, {0xf0, 0x80000000, 0x3e007e00, 0x3e007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x3e007e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x42007e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0x3c007e01}, {0xf0, 0x80000000, 0xb8007c01, 0xb8007e01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007e01}, {0xf0, 0xfbff0400, 0xb8007c01, 0xfbff7e01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0xb8007e01}, {0xf0, 0x3e007e00, 0xb8007c01, 0x3c007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0xbc007e01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0x3e007e00, 0x80000000, 0x3e007e00},  {0x0, 0xb8007c01, 0x80000000, 0xb8007e01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000400},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e007c00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007e01},
    {0x0, 0x7e000001, 0xfbff0400, 0x7e000400},  {0x0, 0x3e007e00, 0xfbff0400, 0xfbff7e00},
    {0x0, 0xb8007c01, 0xfbff0400, 0xfbff7e01},  {0x0, 0x7e000001, 0x83ff7c00, 0x7e007c00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x3e007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0xb8007e01},
    {0x0, 0x80000000, 0x3e007e00, 0x3e007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfbff7e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x3e007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x42007e00},  {0x0, 0xb8007c01, 0x3e007e00, 0x3c007e01},
    {0x0, 0x80000000, 0xb8007c01, 0xb8007e01},  {0x0, 0x7e000001, 0xb8007c01, 0x7e007e01},
    {0x0, 0xfbff0400, 0xb8007c01, 0xfbff7e01},  {0x0, 0x83ff7c00, 0xb8007c01, 0xb8007e01},
    {0x0, 0x3e007e00, 0xb8007c01, 0x3c007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0xbc007e01},
};

const PackedCapture pk_mul_ieee1[] = {
    {0xf0, 0x7e000001, 0x80000000, 0x7e000000}, {0xf0, 0x3e007e00, 0x80000000, 0x80007e00},
    {0xf0, 0xb8007c01, 0x80000000, 0x7e01},     {0xf0, 0x80000000, 0x7e000001, 0x7e000000},
    {0xf0, 0x7e000001, 0x7e000001, 0x7e000000}, {0xf0, 0xfbff0400, 0x7e000001, 0x7e000000},
    {0xf0, 0x83ff7c00, 0x7e000001, 0x7e007c00}, {0xf0, 0x3e007e00, 0x7e000001, 0x7e007e00},
    {0xf0, 0xb8007c01, 0x7e000001, 0x7e007e01}, {0xf0, 0x7e000001, 0xfbff0400, 0x7e000000},
    {0xf0, 0x3e007e00, 0xfbff0400, 0xfc007e00}, {0xf0, 0xb8007c01, 0xfbff0400, 0x77ff7e01},
    {0xf0, 0x7e000001, 0x83ff7c00, 0x7e007c00}, {0xf0, 0x3e007e00, 0x83ff7c00, 0x85fe7e00},
    {0xf0, 0xb8007c01, 0x83ff7c00, 0x2007e01},  {0xf0, 0x80000000, 0x3e007e00, 0x80007e00},
    {0xf0, 0x7e000001, 0x3e007e00, 0x7e007e00}, {0xf0, 0xfbff0400, 0x3e007e00, 0xfc007e00},
    {0xf0, 0x83ff7c00, 0x3e007e00, 0x85fe7e00}, {0xf0, 0x3e007e00, 0x3e007e00, 0x40807e00},
    {0xf0, 0xb8007c01, 0x3e007e00, 0xba007e01}, {0xf0, 0x80000000, 0xb8007c01, 0x7e01},
    {0xf0, 0x7e000001, 0xb8007c01, 0x7e007e01}, {0xf0, 0xfbff0400, 0xb8007c01, 0x77ff7e01},
    {0xf0, 0x83ff7c00, 0xb8007c01, 0x2007e01},  {0xf0, 0x3e007e00, 0xb8007c01, 0xba007e00},
    {0xf0, 0xb8007c01, 0xb8007c01, 0x34007e01}, {0x0, 0x7e000001, 0x80000000, 0x7e000000},
    {0x0, 0x3e007e00, 0x80000000, 0x80007e00},  {0x0, 0xb8007c01, 0x80000000, 0x7e01},
    {0x0, 0x80000000, 0x7e000001, 0x7e000000},  {0x0, 0x7e000001, 0x7e000001, 0x7e000000},
    {0x0, 0xfbff0400, 0x7e000001, 0x7e000000},  {0x0, 0x83ff7c00, 0x7e000001, 0x7e00fe00},
    {0x0, 0x3e007e00, 0x7e000001, 0x7e007e00},  {0x0, 0xb8007c01, 0x7e000001, 0x7e007e01},
    {0x0, 0x7e000001, 0xfbff0400, 0x7e000000},  {0x0, 0x3e007e00, 0xfbff0400, 0xfc007e00},
    {0x0, 0xb8007c01, 0xfbff0400, 0x77ff7e01},  {0x0, 0x7e000001, 0x83ff7c00, 0x7e00fe00},
    {0x0, 0x3e007e00, 0x83ff7c00, 0x80007e00},  {0x0, 0xb8007c01, 0x83ff7c00, 0x7e01},
    {0x0, 0x80000000, 0x3e007e00, 0x80007e00},  {0x0, 0x7e000001, 0x3e007e00, 0x7e007e00},
    {0x0, 0xfbff0400, 0x3e007e00, 0xfc007e00},  {0x0, 0x83ff7c00, 0x3e007e00, 0x80007e00},
    {0x0, 0x3e007e00, 0x3e007e00, 0x40807e00},  {0x0, 0xb8007c01, 0x3e007e00, 0xba007e01},
    {0x0, 0x80000000, 0xb8007c01, 0x7e01},      {0x0, 0x7e000001, 0xb8007c01, 0x7e007e01},
    {0x0, 0xfbff0400, 0xb8007c01, 0x77ff7e01},  {0x0, 0x83ff7c00, 0xb8007c01, 0x7e01},
    {0x0, 0x3e007e00, 0xb8007c01, 0xba007e00},  {0x0, 0xb8007c01, 0xb8007c01, 0x34007e01},
};

// Check captures in Compatibility (SIMD path) and both exact modes (scalar path).
template <size_t N, typename Call>
void check_packed_captures(Call call, const PackedCapture (&captures)[N], bool ieee) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics :
         {RJ_ARITH_SEMANTICS_COMPATIBILITY, RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
          RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
      for (const auto &test : captures) {
        const uint32_t denorm = (test.mode >> 6) & 3;
        const uint64_t flags = cpu | semantics | (uint64_t((test.mode >> 2) & 3) << 24) |
                               (denorm & 1 ? 0 : RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) |
                               (denorm & 2 ? 0 : RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS) |
                               ((test.mode >> 23) & 1 ? RJ_ARITH_FP16_OVFL : 0) |
                               (ieee ? RJ_ARITH_FP_IEEE_MODE : 0);
        Registers<3, 32> r;
        r.v[0][0] = test.a;
        r.v[1][0] = test.b;
        ASSERT_EQ(call(flags, 1, 0, r.v + 2, r.v, r.v + 1, nullptr), RJ_ARITH_SUCCESS);
        EXPECT_EQ(r.v[2][0], test.d)
            << std::hex << cpu << '/' << semantics << " mode 0x" << test.mode << " ieee " << ieee
            << ": 0x" << test.a << ", 0x" << test.b;
      }
    }
  }
}

} // namespace

TEST(FpPackedBinaryF16, Gfx1100Captures) {
  check_packed_captures(rj_arith_v_pk_add_f16_w32, pk_add_ieee0, false);
  check_packed_captures(rj_arith_v_pk_mul_f16_w32, pk_mul_ieee0, false);
  check_packed_captures(rj_arith_v_pk_add_f16_w32, pk_add_ieee1, true);
  check_packed_captures(rj_arith_v_pk_mul_f16_w32, pk_mul_ieee1, true);
}

TEST(FpPackedBinaryF16, Gfx1201Captures) {
  check_packed_captures(rj_arith_v_pk_add_f16_w32_gfx12, pk_add_gfx12, false);
  check_packed_captures(rj_arith_v_pk_mul_f16_w32_gfx12, pk_mul_gfx12, false);
}

// The SIMD backends retain the inherited scalar Compatibility model across guest modes.
TEST(HalfArithmetic, SimdGuestModes) {
  struct Case {
    decltype(&rj_arith_v_add_f16_w32) call;
    bool packed, legacy;
  };
  const Case cases[] = {{rj_arith_v_add_f16_w32, false, true},
                        {rj_arith_v_sub_f16_w32, false, true},
                        {rj_arith_v_subrev_f16_w32, false, true},
                        {rj_arith_v_mul_f16_w32, false, true},
                        {rj_arith_v_add_f16_w32_gfx12, false, false},
                        {rj_arith_v_sub_f16_w32_gfx12, false, false},
                        {rj_arith_v_subrev_f16_w32_gfx12, false, false},
                        {rj_arith_v_mul_f16_w32_gfx12, false, false},
                        {rj_arith_v_pk_add_f16_w32, true, true},
                        {rj_arith_v_pk_mul_f16_w32, true, true},
                        {rj_arith_v_pk_add_f16_w32_gfx12, true, false},
                        {rj_arith_v_pk_mul_f16_w32_gfx12, true, false}};
  const auto levels = rocjitsu::arith::test::supported_cpu_levels();
  std::minstd_rand random;
  const uint32_t special[] = {0x00008000, 0x80000000, 0x000103ff,
                              0x7bff7bff, 0x7c00fc00, 0x7d237e12};
  for (const auto &test : cases) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      for (unsigned control = 0; control < 16; ++control) {
        const uint64_t flags = RJ_ARITH_SEMANTICS_COMPATIBILITY | (uint64_t(rounding) << 24) |
                               (control & 1 ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                               (control & 2 ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                               (control & 4 ? RJ_ARITH_FP16_OVFL : 0) |
                               (control & 8 && test.legacy ? RJ_ARITH_FP_DX10_CLAMP_OFF : 0);
        for (unsigned variant = 0; variant < 8; ++variant) {
          const uint32_t modifiers =
              test.packed ? (variant & 1 ? RJ_ARITH_PK_NEG_LO_A | RJ_ARITH_PK_NEG_HI_B : 0) |
                                (variant & 2 ? RJ_ARITH_PK_CLAMP : 0) |
                                (variant & 4 ? RJ_ARITH_PK_LO_A_HIGH | RJ_ARITH_PK_HI_B_LOW : 0)
                          : (variant % 4) * RJ_ARITH_ALU_OMOD_2 |
                                (variant & 4 ? RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_B |
                                                   RJ_ARITH_ALU_HIGH_D | RJ_ARITH_ALU_NEG_A |
                                                   RJ_ARITH_ALU_CLAMP
                                             : 0);
          for (int batch = 0; batch < 4; ++batch) {
            uint32_t a[32], b[32], reference[32], actual[32];
            for (int lane = 0; lane < 32; ++lane) {
              a[lane] = lane < 6 ? special[lane] : rocjitsu::arith::test::random_word(random);
              b[lane] = lane < 6 ? special[(lane + batch) % 6]
                                 : rocjitsu::arith::test::random_word(random);
              reference[lane] = a[lane];
            }
            const uint32_t *x = a, *y = b;
            uint32_t *d = reference, status = 0x80;
            const uint32_t exec_mask = batch & 1 ? 0xa5555555U : 0xffffffffU;
            ASSERT_EQ(test.call(flags, exec_mask, modifiers, &d, &x, &y, &status),
                      RJ_ARITH_SUCCESS);
            const uint32_t expected_status = status;
            for (uint64_t cpu : levels) {
              status = 0x80;
              std::copy(a, a + 32, actual);
              d = actual;
              x = actual;
              ASSERT_EQ(test.call(flags | cpu, exec_mask, modifiers, &d, &x, &y, &status),
                        RJ_ARITH_SUCCESS);
              for (int lane = 0; lane < 32; ++lane) {
                ASSERT_EQ(actual[lane], reference[lane])
                    << int(&test - cases) << '/' << cpu << '/' << rounding << '/' << control << '/'
                    << variant << '/' << batch << '/' << lane;
              }
              EXPECT_EQ(status, expected_status);
            }
          }
        }
      }
    }
  }
}

// CDNA Compatibility flushes after FP16 rounding and scales SDWA before narrowing.
TEST(PackedHalfArithmetic, CdnaCompatibilityOutputStages) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto call : {rj_arith_v_pk_mul_f16_w32_gfx942, rj_arith_v_pk_mul_f16_w32_gfx1250}) {
      uint32_t a[32] = {0x3bff3bff}, b[32] = {0x04000400}, d[32] = {};
      const uint32_t *pa = a, *pb = b;
      uint32_t *pd = d;
      ASSERT_EQ(call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1,
                     0, &pd, &pa, &pb, nullptr),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(d[0], 0x04000400U);
    }
    struct Case {
      decltype(&rj_arith_v_add_f16_w32_gfx942) call;
      uint32_t a, b, omod, expected;
    };
    const Case cases[] = {
        {rj_arith_v_add_f16_w32_gfx942, 0x7bff, 0x7bff, RJ_ARITH_ALU_OMOD_HALF, 0x7bff},
        {rj_arith_v_mul_f16_w32_gfx942, 0x0400, 0x3800, RJ_ARITH_ALU_OMOD_4, 0x0800},
        {rj_arith_v_mul_f16_w32_gfx942, 0x3bff, 0x0400, 0, 0x0400}};
    for (const auto &test : cases) {
      uint32_t a[32] = {test.a}, b[32] = {test.b}, d[32] = {0xdead0000};
      const uint32_t *pa = a, *pb = b;
      uint32_t *pd = d;
      uint32_t status = 0;
      ASSERT_EQ(
          test.call(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1,
                    test.omod | RJ_ARITH_ALU_SDWA, &pd, &pa, &pb, &status),
          RJ_ARITH_SUCCESS);
      EXPECT_EQ(d[0], 0xdead0000U | test.expected);
    }
  }
}

// Only gfx942 inherits CDNA3's ordinary arithmetic-step status. The same numerical
// core serves older targets without reporting, and Loose never accesses status.
TEST(PackedHalfArithmetic, CdnaOrdinaryCompatibilityStatus) {
  using Wave32 = decltype(&rj_arith_v_add_f16_w32_gfx942);
  using Wave64 = decltype(&rj_arith_v_add_f16_w64_gfx942);
  struct Case {
    Wave32 wave32, unreported;
    Wave64 wave64;
    uint16_t a, b;
    uint32_t causes;
  };
  const Case cases[] = {
      {rj_arith_v_add_f16_w32_gfx942, rj_arith_v_add_f16_w32_gfx908, rj_arith_v_add_f16_w64_gfx942,
       0x3c00, 0x1000, RJ_ARITH_EXCEPTION_INEXACT},
      {rj_arith_v_sub_f16_w32_gfx942, rj_arith_v_sub_f16_w32_gfx908, rj_arith_v_sub_f16_w64_gfx942,
       0x7c00, 0x7c00, RJ_ARITH_EXCEPTION_INVALID},
      {rj_arith_v_subrev_f16_w32_gfx942, rj_arith_v_subrev_f16_w32_gfx908,
       rj_arith_v_subrev_f16_w64_gfx942, 0x7bff, 0xfbff,
       RJ_ARITH_EXCEPTION_OVERFLOW | RJ_ARITH_EXCEPTION_INEXACT},
      {rj_arith_v_mul_f16_w32_gfx942, rj_arith_v_mul_f16_w32_gfx908, rj_arith_v_mul_f16_w64_gfx942,
       0x0001, 0x3800,
       RJ_ARITH_EXCEPTION_INPUT_DENORM | RJ_ARITH_EXCEPTION_UNDERFLOW | RJ_ARITH_EXCEPTION_INEXACT},
      {rj_arith_v_mul_f16_w32_gfx942, rj_arith_v_mul_f16_w32_gfx908, rj_arith_v_mul_f16_w64_gfx942,
       0x0400, 0x3800, 0},
      {rj_arith_v_add_f16_w32_gfx942, rj_arith_v_add_f16_w32_gfx908, rj_arith_v_add_f16_w64_gfx942,
       0x7e01, 0x3c00, 0},
      {rj_arith_v_add_f16_w32_gfx942, rj_arith_v_add_f16_w32_gfx908, rj_arith_v_add_f16_w64_gfx942,
       0x7c01, 0x3c00, RJ_ARITH_EXCEPTION_INVALID},
  };
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (const auto &test : cases) {
      for (bool alias : {false, true}) {
        for (bool high : {false, true}) {
          const uint32_t modifiers = high ? RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_HIGH_B : 0;
          for (uint64_t semantics : {RJ_ARITH_SEMANTICS_LOOSE, RJ_ARITH_SEMANTICS_COMPATIBILITY}) {
            uint32_t a[64] = {}, b[64] = {}, d[64] = {};
            a[31] = a[63] = uint32_t(test.a) << (high ? 16 : 0);
            b[31] = b[63] = uint32_t(test.b) << (high ? 16 : 0);
            // This inactive signaling NaN must not contribute exceptions.
            a[0] = 0x7c017c01;
            const uint32_t *pa = a, *pb = b;
            uint32_t *pd = alias ? a : d;
            uint32_t status = 0x80;
            const bool reporting = semantics == RJ_ARITH_SEMANTICS_COMPATIBILITY;
            const uint32_t expected = 0x80 | (reporting ? test.causes : 0);
            ASSERT_EQ(test.wave64(cpu | semantics, 0x8000000080000000ULL, modifiers, &pd, &pa, &pb,
                                  reporting ? &status : nullptr),
                      RJ_ARITH_SUCCESS);
            EXPECT_EQ(status, expected);
            a[31] = uint32_t(test.a) << (high ? 16 : 0);
            ASSERT_EQ(test.wave32(cpu | semantics, 0x80000000U, modifiers, &pd, &pa, &pb,
                                  reporting ? &status : nullptr),
                      RJ_ARITH_SUCCESS);
            EXPECT_EQ(status, expected);
            a[31] = uint32_t(test.a) << (high ? 16 : 0);
            status = 0x80;
            ASSERT_EQ(
                test.unreported(cpu | semantics, 0x80000000U, modifiers, &pd, &pa, &pb, &status),
                RJ_ARITH_SUCCESS);
            EXPECT_EQ(status, 0x80U);
          }
        }
      }
    }
    // The classifier must see DPP's source, including FI reads from inactive lanes.
    for (bool fi : {false, true}) {
      uint32_t a[64] = {}, b[64] = {}, d[64] = {};
      a[1] = a[33] = 0x7c01;
      const uint32_t *pa = a, *pb = b;
      uint32_t *pd = d;
      uint32_t status = 0x80;
      const uint64_t modifiers =
          RJ_ARITH_DPP8 | (fi ? RJ_ARITH_DPP_FI : 0) | (1ULL << RJ_ARITH_DPP8_SELECT_SHIFT);
      ASSERT_EQ(rj_arith_v_add_f16_w64_gfx942(cpu | RJ_ARITH_SEMANTICS_COMPATIBILITY,
                                              0x100000001ULL, modifiers, &pd, &pa, &pb, &status),
                RJ_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | (fi ? RJ_ARITH_EXCEPTION_INVALID : 0));
    }
  }
}

TEST(HalfArithmetic, Gfx12StatusMayShareAnUpperSource) {
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    uint32_t a[64]{}, b[64]{}, d[64]{};
    a[0] = 0x7c01;
    a[63] = 0x3c00;
    const uint32_t *x = a, *y = b;
    uint32_t *z = d;
    ASSERT_EQ(rj_arith_v_add_f16_w64_gfx12(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                                           (uint64_t{1} << 63) | 1, 0, &z, &x, &y, a + 63),
              RJ_ARITH_SUCCESS);
    EXPECT_EQ(d[63], 0x3c00u);
    EXPECT_EQ(a[63], 0x3c00u | RJ_ARITH_EXCEPTION_INVALID);
    d[63] = 0xdeadbeef;
    EXPECT_EQ(rj_arith_v_add_f16_w64_gfx12(cpu | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
                                           uint64_t{1} << 63, 0, &z, &x, &y, nullptr),
              RJ_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(d[63], 0xdeadbeefu);
  }
}
