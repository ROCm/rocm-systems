// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for reciprocal, reciprocal-square-root, and square-root entry points.

#include "math/older_half_unary_test.h"
#include "math/unary_test.h"
#include "rj_arith/detail/rj_arith_math.h"
#include <array>

TEST(RdnaSqrtF32, ExplicitStatusRequiresStorageForNonemptyExec) {
  constexpr uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  constexpr uint64_t no_rows =
      RJ_INTERNAL_ARITH_DPP16 | (uint64_t{0xe4} << RJ_INTERNAL_ARITH_DPP_CTRL_SHIFT);
  auto check = [&](auto sqrt) {
    EXPECT_EQ(sqrt(flags, 1, 0, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(sqrt(flags, 1, no_rows, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(sqrt(flags, 0, 0, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
  };
  check(rj_internal_arith_v_sqrt_f32_w32);
  check(rj_internal_arith_v_sqrt_f32_w32_gfx10);
  check(rj_internal_arith_v_sqrt_f32_w32_gfx12);
  check(rj_internal_arith_v_sqrt_f32_w64);
  check(rj_internal_arith_v_sqrt_f32_w64_gfx10);
  check(rj_internal_arith_v_sqrt_f32_w64_gfx12);
}

namespace {

// Lanes 0 and Lanes-1 hold 9 (sqrt raises INEXACT); every other lane is inactive.
template <int Lanes, typename Call> void check_sqrt_null_status(Call sqrt, uint64_t guest) {
  using rocjitsu::arith::test::Registers;
  using rocjitsu::arith::test::WaveMask;
  const auto exec = WaveMask<Lanes>(1) | (WaveMask<Lanes>(1) << (Lanes - 1));
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    SCOPED_TRACE(::testing::Message() << cpu);
    Registers<2, Lanes> r;
    for (int lane = 0; lane < Lanes; ++lane) {
      r.v[0][lane] = 0x41100000U;
      r.v[1][lane] = 0xdeadbeefU;
    }
    ASSERT_EQ(sqrt(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | guest, exec,
                   0, r.v[1], r.v[0], nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    for (int lane = 0; lane < Lanes; ++lane) {
      EXPECT_EQ(r.v[1][lane], 0xdeadbeefU) << lane;
      EXPECT_EQ(r.v[0][lane], 0x41100000U) << lane;
    }
  }
}

} // namespace

// Mode 3 rejects missing status storage before writing any destination lane.
// Pre-GFX12 entries get DX10_CLAMP_OFF so that the lanes would otherwise report.
TEST(RdnaSqrtF32, NullStatusRejectsMode3WithoutWrites) {
  check_sqrt_null_status<32>(rj_internal_arith_v_sqrt_f32_w32, RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  check_sqrt_null_status<32>(rj_internal_arith_v_sqrt_f32_w32_gfx10,
                             RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  check_sqrt_null_status<32>(rj_internal_arith_v_sqrt_f32_w32_gfx12, 0);
  check_sqrt_null_status<64>(rj_internal_arith_v_sqrt_f32_w64, RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  check_sqrt_null_status<64>(rj_internal_arith_v_sqrt_f32_w64_gfx10,
                             RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  check_sqrt_null_status<64>(rj_internal_arith_v_sqrt_f32_w64_gfx12, 0);
}

namespace {

// The exact FP32 RCP/RSQ/SQRT backends skip the sparse correction lookup unless
// a lane's polynomial residual falls inside a narrow guard window, and repair a
// short list of single-multiply boundary deltas by hand. Both are claims about
// the whole index space, which sampled keys cannot gate: sweep every index and
// require each CPU level to reproduce the scalar model exactly.
template <typename Call> void check_every_index(Call call, uint32_t indices) {
  const std::vector<uint64_t> cpus = rocjitsu::arith::test::supported_cpu_levels();
  if (cpus.size() < 2) {
    GTEST_SKIP() << "no SIMD backend on this host";
  }
  for (uint32_t base = 0; base < indices; base += 32) {
    uint32_t input[32], expected[32];
    for (int lane = 0; lane < 32; ++lane) {
      input[lane] = 0x3f800000U + base + uint32_t(lane);
    }
    const uint32_t *a = input;
    uint32_t *d = expected;
    ASSERT_EQ(call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, UINT32_MAX, 0, d, a, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    for (uint64_t cpu : cpus) {
      uint32_t actual[32];
      uint32_t *out = actual;
      ASSERT_EQ(
          call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT | cpu, UINT32_MAX, 0, out, a, nullptr),
          RJ_INTERNAL_ARITH_SUCCESS);
      for (int lane = 0; lane < 32; ++lane) {
        ASSERT_EQ(actual[lane], expected[lane]) << std::hex << input[lane] << '/' << cpu;
      }
    }
  }
}

} // namespace

// RCP reads a 23-bit mantissa index.
TEST(MathRcpF32W32Gfx12, EveryIndexMatchesModel) {
  check_every_index(rj_internal_arith_v_rcp_f32_w32_gfx12, 1U << 23);
}

// RSQ and SQRT read a 24-bit index: mantissa plus exponent parity.
TEST(MathRsqF32W32Gfx12, EveryIndexMatchesModel) {
  check_every_index(rj_internal_arith_v_rsq_f32_w32_gfx12, 1U << 24);
}

TEST(MathSqrtF32W32Gfx12, EveryIndexMatchesModel) {
  check_every_index(rj_internal_arith_v_sqrt_f32_w32_gfx12, 1U << 24);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_sqrt_f32_w32, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_rcp_f32_w32, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, false>(rj_internal_arith_v_rsq_f32_w32, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_sqrt_f32_w32_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_rcp_f32_w32_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, false, true>(rj_internal_arith_v_rsq_f32_w32_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_sqrt_f32_w64, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_rcp_f32_w64, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, false>(rj_internal_arith_v_rsq_f32_w64, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_sqrt_f32_w64_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_rcp_f32_w64_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF32W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, false, true>(rj_internal_arith_v_rsq_f32_w64_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_sqrt_f16_w32, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_rcp_f16_w32, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, false>(rj_internal_arith_v_rsq_f16_w32, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_sqrt_f16_w32_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_rcp_f16_w32_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<32, true, true>(rj_internal_arith_v_rsq_f16_w32_gfx12, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_sqrt_f16_w64, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_rcp_f16_w64, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, false>(rj_internal_arith_v_rsq_f16_w64, 6);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathSqrtF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_sqrt_f16_w64_gfx12, 4);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRcpF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_rcp_f16_w64_gfx12, 5);
}

// Check unary math results and semantics/status support across CPU levels.
TEST(MathRsqF16W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_unary<64, true, true>(rj_internal_arith_v_rsq_f16_w64_gfx12, 6);
}

// Inherited half mappings share selected-half aliasing and qualification checks.
TEST(MathOlderHalfRoots, Arithmetic) {
  rocjitsu::arith::test::check_older_half_unary<32>(rj_internal_arith_v_rcp_f16_w32_gfx908, 5);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_internal_arith_v_rcp_f16_w64_gfx908, 5);
  rocjitsu::arith::test::check_older_half_unary<32>(rj_internal_arith_v_rsq_f16_w32_gfx908, 6);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_internal_arith_v_rsq_f16_w64_gfx908, 6);
  rocjitsu::arith::test::check_older_half_unary<32>(rj_internal_arith_v_sqrt_f16_w32_gfx908, 7);
  rocjitsu::arith::test::check_older_half_unary<64>(rj_internal_arith_v_sqrt_f16_w64_gfx908, 7);
}

// The selected high half participates in SQRT and exception classification even
// when source and destination alias in the last lane of the wave.
TEST(MathSqrtF16W64, CapturedSelectedHalfValueAndStatus) {
  for (auto call : {rj_internal_arith_v_sqrt_f16_w64_gfx10, rj_internal_arith_v_sqrt_f16_w64,
                    rj_internal_arith_v_sqrt_f16_w64_gfx12}) {
    const bool g12 = call == rj_internal_arith_v_sqrt_f16_w64_gfx12;
    for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                       (g12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
      for (const auto &[input, value, causes] : {std::array<uint32_t, 3>{0x4880, 0x4200, 0x20},
                                                 {0x4400, 0x4000, 0},
                                                 {1, 0x0c00, 2},
                                                 {0x8001, 0xfe00, 1},
                                                 {0x7c05, g12 ? 0x7e05u : 0x7c05u, 1}}) {
        uint32_t data[64]{}, state = 0x10;
        uint32_t *d = data;
        const uint32_t *a = data;
        data[63] = input << 16 | 0x7c01;
        ASSERT_EQ(call(flags, 1ull << 63,
                       RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_D, d, a, &state),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(data[63], (value << 16) | 0x7c01);
        EXPECT_EQ(state, 0x10 | causes);
      }
    }
  }
}

// Captured MODE 0xf0 on RX 9070. Use one active upper lane, a preserved sticky
// seed, and aliased A/D to distinguish input classification from result classification.
TEST(MathSfuW64, CapturedValuesAndLocalCauses) {
  using Call = decltype(&rj_internal_arith_v_rcp_f32_w64);
  struct Case {
    Call call;
    uint32_t input, result, causes;
  };
  const Case cases[] = {
      {rj_internal_arith_v_rcp_f16_w64_gfx12, 0xdead0001, 0xdead7c00, 0x2a},
      {rj_internal_arith_v_rsq_f16_w64_gfx12, 0xdead4000, 0xdead39a8, 0x20},
      {rj_internal_arith_v_exp_f16_w64_gfx12, 0xdead0001, 0xdead3c00, 0x22},
      {rj_internal_arith_v_log_f16_w64_gfx12, 0xdead0001, 0xdeadce00, 0x02},
      {rj_internal_arith_v_rcp_f32_w64_gfx12, 1, 0x7f800000, 0x04},
      {rj_internal_arith_v_rsq_f32_w64_gfx12, 0x40000000, 0x3f3504f3, 0x20},
      {rj_internal_arith_v_exp_f32_w64_gfx12, 0x7f800001, 0x7fc00001, 0x01},
      {rj_internal_arith_v_log_f32_w64_gfx12, 1, 0xff800000, 0x04},
  };
  for (const auto &c : cases) {
    for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      uint32_t storage[64]{};
      storage[63] = c.input;
      const uint32_t *src = storage;
      uint32_t *dest = storage;
      uint32_t status = 0x80;
      ASSERT_EQ(c.call(cpu | policy, uint64_t(1) << 63, 0, dest, src, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(storage[63], c.result);
      EXPECT_EQ(storage[0], 0u);
      EXPECT_EQ(status, c.causes | 0x80);
    }
  }
}

// RX 5700 XT and RX 6800 XT. With preserved input and flushed
// output, div:2 flushes a newly tiny result to signed zero and mutes causes.
TEST(MathSfuW64, Gfx10SdwaDivisionByTwoPreservesUnderflowSign) {
  const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                          RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                          RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  const uint32_t mode = RJ_INTERNAL_ARITH_ALU_SDWA | RJ_INTERNAL_ARITH_ALU_OMOD_HALF;
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    for (auto call :
         {rj_internal_arith_v_rcp_f16_w64_gfx10, rj_internal_arith_v_sin_f16_w64_gfx10}) {
      uint32_t data[64]{};
      data[63] = call == rj_internal_arith_v_rcp_f16_w64_gfx10 ? 0xdeadf001 : 0xdead80a3;
      uint32_t status = 0x40;
      ASSERT_EQ(call(cpu | policy, 1ull << 63, mode, data, data, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(data[63], 0xdead8000u);
      EXPECT_EQ(status, 0x40u);
    }
  }
}

TEST(MathSfuW32, MissingStatusCheckedBeforeDppMasksEveryDestination) {
  const auto mode = rocjitsu::arith::test::dpp16_mode(0x111, true, false, 0, 15);
  const auto report = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  for (auto call : {rj_internal_arith_v_sin_f16_w32_gfx10, rj_internal_arith_v_cos_f16_w32_gfx10,
                    rj_internal_arith_v_sin_f16_w32, rj_internal_arith_v_cos_f16_w32,
                    rj_internal_arith_v_sin_f16_w32_gfx12, rj_internal_arith_v_cos_f16_w32_gfx12}) {
    EXPECT_EQ(call(report, 1, mode, nullptr, nullptr, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(call(report, 0, mode, nullptr, nullptr, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(
        call(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, mode, nullptr, nullptr, nullptr),
        RJ_INTERNAL_ARITH_SUCCESS);
  }
}

// gfx1201 E64-DPP row_shr:1, FI=1, captured at MODE=0xf0. The inactive
// neighbor's high half supplies the result and cause. A and D alias.
TEST(MathSfuW64, HalfDppInactiveNeighborSuppliesSelectedHalf) {
  using Call = decltype(&rj_internal_arith_v_sqrt_f16_w64_gfx12);
  const struct {
    Call call;
    uint16_t result;
  } cases[] = {
      {rj_internal_arith_v_sqrt_f16_w64_gfx12, 0x3f4e},
      {rj_internal_arith_v_rcp_f16_w64_gfx12, 0x34cd},
      {rj_internal_arith_v_rsq_f16_w64_gfx12, 0x3862},
      {rj_internal_arith_v_exp_f16_w64_gfx12, 0x490b},
      {rj_internal_arith_v_log_f16_w64_gfx12, 0x3ef3},
      {rj_internal_arith_v_sin_f16_w64_gfx12, 0x3ae9},
      {rj_internal_arith_v_cos_f16_w64_gfx12, 0xb807},
  };
  for (auto [call, result] : cases) {
    for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      const auto mode = rocjitsu::arith::test::dpp16_mode(0x111, true, false, 15, 15) |
                        RJ_INTERNAL_ARITH_ALU_HIGH_A;
      std::array<uint32_t, 64> words;
      words.fill(0x45008001);
      words[62] = 0x42ab7c01;
      auto expected = words;
      expected[63] = 0x45000000u | result;
      auto *dest = words.data();
      const auto *src = words.data();
      uint32_t state = 0x55;
      ASSERT_EQ(call(cpu | policy, 1ull << 63, mode, dest, src, &state), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(words, expected);
      EXPECT_EQ(state, 0x75u);
    }
  }
}

// gfx1201 hardware-verified status for v_sqrt_f32: sNaN and negative normal/inf raise INV;
// negative subnormal flushes without INV; positive non-exact normal raises INX unless OMOD/CLAMP.
TEST(MathSqrtF32Gfx12, StatusRules) {
  using namespace rocjitsu::arith::test;
  const struct {
    uint32_t input;
    uint32_t mode;
    uint32_t causes;
  } cases[] = {
      {0x40800000U, 0, 0},
      {0x40000000U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INEXACT},
      {0x40000000U, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0},
      {0x40000000U, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      {0x80000001U, 0, 0},
      {0xc0800000U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
      {0xc0800000U, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      {0x7f800001U, 0, RJ_INTERNAL_ARITH_EXCEPTION_INVALID},
      {0x7fc00000U, 0, 0},
  };
  for (uint64_t cpu : supported_cpu_levels()) {
    const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &sample : cases) {
      Registers<2, 32> r;
      r.v[0][0] = sample.input;
      uint32_t status = 0x80U;
      ASSERT_EQ(rj_internal_arith_v_sqrt_f32_w32_gfx12(cpu | semantics, 1U, sample.mode, r.v[1],
                                                       r.v[0], &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U | sample.causes);
    }
  }
}

// IEEE disables numerical scaling on pre-GFX12 RDNA. Its encoded OMOD still disables all causes.
// CDNA SQRT entries do not inherit RDNA status and reject mode 3.
TEST(MathSqrtF32, EncodedControlsAndCdnaIsolation) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call : {rj_internal_arith_v_sqrt_f32_w32_gfx10, rj_internal_arith_v_sqrt_f32_w32,
                      rj_internal_arith_v_sqrt_f32_w32_gfx12}) {
      const bool gfx12 = call == rj_internal_arith_v_sqrt_f32_w32_gfx12;
      const uint64_t semantics = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      for (bool dx10_off : {false, true}) {
        if (gfx12 && dx10_off) {
          continue;
        }
        const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                               (dx10_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
        for (uint32_t modifier : {0U, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_CLAMP}) {
          Registers<2, 32> r;
          r.v[0][0] = 0x40000000U;
          r.v[0][1] = 0x7f800001U;
          r.v[0][2] = 0x80000001U;
          uint32_t status = 0x80U;
          ASSERT_EQ(call(flags, 7, modifier, r.v[0], r.v[0], &status), RJ_INTERNAL_ARITH_SUCCESS);
          const uint32_t causes = modifier == RJ_INTERNAL_ARITH_ALU_CLAMP || (!gfx12 && !dx10_off)
                                      ? 0
                                  : modifier == RJ_INTERNAL_ARITH_ALU_OMOD_2 ? (gfx12 ? 1U : 0U)
                                                                             : 0x21U;
          EXPECT_EQ(status, 0x80U | causes);
          EXPECT_EQ(r.v[0][0], modifier == RJ_INTERNAL_ARITH_ALU_CLAMP ? 0x3f800000U
                               : gfx12 && modifier                     ? 0x403504f3U
                                                                       : 0x3fb504f3U);
        }
      }
    }
    for (auto call :
         {rj_internal_arith_v_sqrt_f32_w32_gfx942, rj_internal_arith_v_sqrt_f32_w32_gfx950,
          rj_internal_arith_v_sqrt_f32_w32_gfx1250}) {
      Registers<2, 32> r;
      r.v[0][0] = 0x80000001U;
      r.v[0][1] = 0x40000000U;
      uint32_t status = 0x80U;
      EXPECT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS, 3, 0,
                     r.v[1], r.v[0], &status),
                call != rj_internal_arith_v_sqrt_f32_w32_gfx1250
                    ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
                    : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
      EXPECT_EQ(status, 0x80U);
      EXPECT_EQ(r.v[1][0], 0xdeadbeefU);
      EXPECT_EQ(r.v[1][1], 0xdeadbeefU);
    }
  }
}

namespace {

// The archived four-chip row_shr:1 probe writes 0, preserves 3, or computes sqrt(5)
// depending on source accessibility. Exercise the last DPP16 row in each wave width.
template <int Lanes, typename Call> void check_sqrt_dpp(Call call, bool gfx12) {
  using namespace rocjitsu::arith::test;
  constexpr int base = Lanes - 16;
  constexpr uint64_t first_lane = uint64_t{1} << base;
  constexpr uint32_t sentinel = 0x40400000;
  const unsigned last_row = 1u << (base / 16);
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                               RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS}) {
      const bool report = semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
      const uint64_t flags = cpu | semantics | RJ_INTERNAL_ARITH_FP_IEEE_MODE |
                             (gfx12 ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
      SCOPED_TRACE(::testing::Message() << Lanes << '/' << gfx12 << '/' << cpu << '/' << semantics);
      for (bool fi : {false, true}) {
        for (bool bound : {false, true}) {
          const uint64_t mode = dpp16_mode(0x111, fi, bound, last_row, 1);
          for (int offset : {0, 1}) {
            Registers<2, Lanes> r;
            r.v[0][base] = 0x40a00000;
            r.v[1][base + offset] = sentinel;
            uint32_t status = 0x8040;
            ASSERT_EQ(call(flags, first_lane << offset, mode, r.v[1], r.v[0], &status),
                      RJ_INTERNAL_ARITH_SUCCESS);
            const bool reads_five = offset && fi;
            EXPECT_EQ(r.v[1][base + offset], reads_five ? 0x400f1bbdU : bound ? 0U : sentinel);
            EXPECT_EQ(status,
                      0x8040U | (report && reads_five ? RJ_INTERNAL_ARITH_EXCEPTION_INEXACT : 0));
          }
        }
      }

      // Row-share reads the active source from a write-disabled bank. Only bank 1
      // can write. Its routed -9 becomes +9; the unused sNaN must not raise INVALID.
      for (unsigned rows : {0u, last_row}) {
        for (unsigned banks : {0u, 2u}) {
          Registers<2, Lanes> r;
          r.v[0][base] = 0xc1100000;
          r.v[0][base + 6] = 0x7f800001;
          r.v[1][base] = r.v[1][base + 6] = 0xdeadbeef;
          const uint64_t mode =
              dpp16_mode(0x150, false, false, rows, banks) | RJ_INTERNAL_ARITH_ALU_ABS_A;
          uint32_t status = 0x8040;
          ASSERT_EQ(call(flags, first_lane | (first_lane << 6), mode, r.v[1], r.v[0], &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(r.v[1][base], 0xdeadbeefU);
          EXPECT_EQ(r.v[1][base + 6], rows && banks ? 0x40400000U : 0xdeadbeefU);
          EXPECT_EQ(status,
                    0x8040U | (report && rows && banks ? RJ_INTERNAL_ARITH_EXCEPTION_INEXACT : 0));
        }
      }

      // Swap the last two lanes in place. Read both original values before the first write.
      // Under IEEE, raw OMOD still suppresses pre-gfx12 causes even though scaling is disabled.
      constexpr uint64_t swap = RJ_INTERNAL_ARITH_DPP8 |
                                (uint64_t{7} << (RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT + 18)) |
                                (uint64_t{6} << (RJ_INTERNAL_ARITH_DPP8_SELECT_SHIFT + 21));
      for (bool fi : {false, true}) {
        Registers<1, Lanes> r;
        r.v[0][Lanes - 2] = sentinel;
        r.v[0][Lanes - 1] = 0x41100000; // 9
        uint32_t status = 0x8040;
        ASSERT_EQ(call(flags, first_lane << 14, swap | (fi ? RJ_INTERNAL_ARITH_DPP_FI : 0), r.v[0],
                       r.v[0], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[0][Lanes - 2], fi ? 0x40400000U : 0U);
        EXPECT_EQ(r.v[0][Lanes - 1], 0x41100000U);
        EXPECT_EQ(status, 0x8040U | (report && fi ? RJ_INTERNAL_ARITH_EXCEPTION_INEXACT : 0));
      }
      // NEG acts on zero supplied by the router, including an out-of-bounds lane.
      for (uint64_t mode :
           {dpp16_mode(0x111, true, true, last_row, 15), uint64_t(RJ_INTERNAL_ARITH_DPP8)}) {
        Registers<1, Lanes> r;
        r.v[0][base + 1] = r.v[0][base] = sentinel;
        uint32_t status = 0x8040;
        const int lane = mode & RJ_INTERNAL_ARITH_DPP16 ? base : base + 1;
        ASSERT_EQ(call(flags, uint64_t{1} << lane, mode | RJ_INTERNAL_ARITH_ALU_NEG_A, r.v[0],
                       r.v[0], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[0][lane], 0x80000000U);
        EXPECT_EQ(status, 0x8040U);
      }
      const struct {
        uint32_t modifier, low_pre12, low_gfx12, high, causes_pre12, causes_gfx12;
      } swaps[] = {
          {RJ_INTERNAL_ARITH_ALU_ABS_A, 0x40400000, 0x40400000, 0x40000000, 0x20, 0x20},
          {RJ_INTERNAL_ARITH_ALU_NEG_A, 0x40400000, 0x40400000, 0xffc00000, 0x21, 0x21},
          {RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x40400000, 0x40c00000,
           0xffc00000, 0, 1},
          {RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A, 0xffc00000, 0xffc00000,
           0xffc00000, 1, 1},
      };
      for (const auto &sample : swaps) {
        Registers<1, Lanes> r;
        r.v[0][Lanes - 2] = 0x40800000; // 4
        r.v[0][Lanes - 1] = 0xc1100000; // -9
        uint32_t status = 0x8040;
        ASSERT_EQ(call(flags, (first_lane << 14) | (first_lane << 15), swap | sample.modifier,
                       r.v[0], r.v[0], &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[0][Lanes - 2], gfx12 ? sample.low_gfx12 : sample.low_pre12);
        EXPECT_EQ(r.v[0][Lanes - 1], sample.high);
        EXPECT_EQ(status,
                  0x8040U | (report ? (gfx12 ? sample.causes_gfx12 : sample.causes_pre12) : 0));
      }

      for (uint64_t exec : {uint64_t{0}, first_lane << 15}) {
        const uint64_t row_shift = dpp16_mode(0x111, 1, 1, last_row, 15);
        const uint64_t invalid_modes[] = {
            row_shift | RJ_INTERNAL_ARITH_DPP8,      row_shift | (uint64_t{1} << 63),
            row_shift | RJ_INTERNAL_ARITH_ALU_ABS_B, row_shift | RJ_INTERNAL_ARITH_ALU_SDWA,
            dpp16_mode(0x130, 1, 1, last_row, 15),   RJ_INTERNAL_ARITH_DPP_FI};
        for (auto mode : invalid_modes) {
          uint32_t status = 0x55;
          ASSERT_EQ(call(flags, exec, mode, nullptr, nullptr, &status),
                    RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
          EXPECT_EQ(status, 0x55U);
        }
      }
    }
  }
}
} // namespace

TEST(MathSqrtF32, RdnaDppStatusAndRouting) {
  check_sqrt_dpp<32>(rj_internal_arith_v_sqrt_f32_w32_gfx10, false);
  check_sqrt_dpp<64>(rj_internal_arith_v_sqrt_f32_w64_gfx10, false);
  check_sqrt_dpp<32>(rj_internal_arith_v_sqrt_f32_w32, false);
  check_sqrt_dpp<64>(rj_internal_arith_v_sqrt_f32_w64, false);
  check_sqrt_dpp<32>(rj_internal_arith_v_sqrt_f32_w32_gfx12, true);
  check_sqrt_dpp<64>(rj_internal_arith_v_sqrt_f32_w64_gfx12, true);
}
