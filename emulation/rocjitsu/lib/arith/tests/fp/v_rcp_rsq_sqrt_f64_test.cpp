// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for FP64 reciprocal, reciprocal square root, and square root.

#include "common/cpu.h"
#include "common/registers.h"
#include "common/wave.h"
#include "fp/loose_unary_f64.h"
#include "fp/reference.h"
#include "fp/trans_f64_test.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>
#include <stddef.h>
#include <stdint.h>

// Check FP64 RCP results and semantics/status support across CPU levels.
TEST(FpRcpF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, false>(rj_internal_arith_v_rcp_f64_w32, 0);
}

// Check FP64 RCP results and semantics/status support across CPU levels.
TEST(FpRcpF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, true>(rj_internal_arith_v_rcp_f64_w32_gfx12, 0);
}

// Check FP64 RCP results and semantics/status support across CPU levels.
TEST(FpRcpF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, false>(rj_internal_arith_v_rcp_f64_w64, 0);
}

// Check FP64 RCP results and semantics/status support across CPU levels.
TEST(FpRcpF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, true>(rj_internal_arith_v_rcp_f64_w64_gfx12, 0);
}

// Check FP64 RSQ results and semantics/status support across CPU levels.
TEST(FpRsqF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, false>(rj_internal_arith_v_rsq_f64_w32, 1);
}

// Check FP64 RSQ results and semantics/status support across CPU levels.
TEST(FpRsqF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, true>(rj_internal_arith_v_rsq_f64_w32_gfx12, 1);
}

// Check FP64 RSQ results and semantics/status support across CPU levels.
TEST(FpRsqF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, false>(rj_internal_arith_v_rsq_f64_w64, 1);
}

// Check FP64 RSQ results and semantics/status support across CPU levels.
TEST(FpRsqF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, true>(rj_internal_arith_v_rsq_f64_w64_gfx12, 1);
}

// Check FP64 SQRT results and semantics/status support across CPU levels.
TEST(FpSqrtF64W32Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, false>(rj_internal_arith_v_sqrt_f64_w32, 2);
}

// Check FP64 SQRT results and semantics/status support across CPU levels.
TEST(FpSqrtF64W32Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<32, true>(rj_internal_arith_v_sqrt_f64_w32_gfx12, 2);
}

// Check FP64 SQRT results and semantics/status support across CPU levels.
TEST(FpSqrtF64W64Gfx11, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, false>(rj_internal_arith_v_sqrt_f64_w64, 2);
}

// Check FP64 SQRT results and semantics/status support across CPU levels.
TEST(FpSqrtF64W64Gfx12, Arithmetic) {
  rocjitsu::arith::test::check_trans_f64<64, true>(rj_internal_arith_v_sqrt_f64_w64_gfx12, 2);
}

// Guest denormal controls affect unary arithmetic on both architectures.
TEST(FpRcpF64, OutputDenormalControls) {
  using namespace rocjitsu::arith::test;
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call : {rj_internal_arith_v_rcp_f64_w32, rj_internal_arith_v_rcp_f64_w32_gfx12}) {
      Registers<4, 32> r;
      write_fp(r.v, 0, 64, 0x7fe8000000000000ULL);
      uint32_t status = 0x80000000U;
      ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                         RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                     1, 0, r.v + 2, r.v, &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(read_fp(r.v + 2, 0, 64), 0U);
      EXPECT_EQ(status, 0x80000000U);
    }
  }
}

// RCP/RSQ/SQRT ignore guest rounding in both the native and the modelled core;
// output scaling still uses that field.
TEST(FpTransF64, GuestRounding) {
  using namespace rocjitsu::arith::test;
  for (auto call : {rj_internal_arith_v_rcp_f64_w32_gfx12, rj_internal_arith_v_rsq_f64_w32_gfx12,
                    rj_internal_arith_v_sqrt_f64_w32_gfx12, rj_internal_arith_v_rcp_f64_w32,
                    rj_internal_arith_v_rsq_f64_w32, rj_internal_arith_v_sqrt_f64_w32}) {
    for (uint64_t cpu : supported_cpu_levels()) {
      {
        Registers<4, 32> r;
        for (int lane = 0; lane < 32; ++lane) {
          write_fp(r.v, lane, 64,
                   0x4008000000000000ULL); // 3, nonexact for each core.
        }
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, ~0U, 0, r.v + 2, r.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint64_t nearest = read_fp(r.v + 2, 0, 64);
        for (uint64_t rounding : {RJ_INTERNAL_ARITH_FP_ROUND_UP, RJ_INTERNAL_ARITH_FP_ROUND_DOWN,
                                  RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
          ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | rounding, ~0U, 0, r.v + 2, r.v,
                         nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(read_fp(r.v + 2, 0, 64), nearest);
        }
      }
    }
  }
}

namespace {
using rocjitsu::arith::test::Registers;
using rocjitsu::arith::test::WaveMask;

enum class Trans { Rcp, Rsq, Sqrt };

// One captured lane. mode is the hardware MODE register: F64 rounding in bits
// 3:2, F64 denormals in bits 7:6 (bit 6 keeps inputs, bit 7 keeps outputs) and
// IEEE in bit 9. Modifiers use the rj-arith instruction flags.
struct Captured {
  const char *name;
  Trans op;
  uint64_t modifiers, input, expected;
  uint32_t mode;
};

// Translate a MODE value into rj-arith guest flags for an F64 result.
uint64_t guest_flags(uint32_t mode) {
  uint64_t flags = uint64_t((mode >> 2) & 3) << 24;
  if (!(mode & 0x40)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (!(mode & 0x80)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (mode & 0x200) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  return flags;
}

// gfx1201 lanes, including the power-of-two neighbors, subnormal sources and
// results, signaling NaNs, and OMOD overflow under round-toward-zero.
const Captured gfx12_lanes[] = {
    {"RcpApproximation", Trans::Rcp, 0, 0x4004000000000000, 0x3fd999999c000000, 0x30},
    {"RcpOneAndHalf", Trans::Rcp, 0, 0x3ff8000000000000, 0x3fe5555554000000, 0x00},
    {"RcpAllFractionBits", Trans::Rcp, 0, 0x3fdfffffffffffff, 0x4000000000000001, 0xc0},
    {"RcpLowFractionBits", Trans::Rcp, 0, 0x3fe0000000000001, 0x3fffffffffffffff, 0x30},
    {"RcpSubnormalResultC0", Trans::Rcp, 0, 0x7fefffffffffffff, 0x0004000000000001, 0xc0},
    {"RcpSubnormalResult30", Trans::Rcp, 0, 0x7fefffffffffffff, 0, 0x30},
    {"RcpSubnormalSourceC0", Trans::Rcp, 0, 0x800fffffffffffff, 0xffd000000af80000, 0xc0},
    {"RcpSubnormalSource30", Trans::Rcp, 0, 0x800fffffffffffff, 0xfff0000000000000, 0x30},
    {"RcpSignalingNan", Trans::Rcp, 0, 0x7ff4000012345678, 0x7ffc000012345678, 0x30},
    {"RcpAbs", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_ABS_A, 0xffefffffffffffff, 0x0004000000000001,
     0xf0},
    {"RcpMul4OverflowTowardZero", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x0010000000000000,
     0x7ff0000000000000, 0xff},
    {"RcpDiv2", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0xd4e86ac4255b6895, 0xaae4f80d140c0000,
     0xf0},
    {"RcpClampNan", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_CLAMP, 0xfff8000000000000, 0, 0x00},
    {"RsqApproximation", Trans::Rsq, 0, 0x4004000000000000, 0x3fe43d1364000000, 0x30},
    {"RsqLowFractionBits", Trans::Rsq, 0, 0x3ff0000000000001, 0x3fefffffffffffff, 0xc0},
    {"RsqNegative", Trans::Rsq, 0, 0xbff0000000000000, 0xfff8000000000000, 0x30},
    {"RsqSubnormalSourceC0", Trans::Rsq, 0, 0x0000000000000001, 0x6180000000000000, 0xc0},
    {"RsqNegativeSubnormalC0", Trans::Rsq, 0, 0x800fffffffffffff, 0xfff8000000000000, 0xc0},
    {"RsqNegativeSubnormal30", Trans::Rsq, 0, 0x800fffffffffffff, 0xfff0000000000000, 0x30},
    {"RsqNeg", Trans::Rsq, RJ_INTERNAL_ARITH_ALU_NEG_A, 0xbff8000000000000, 0x3fea20bd74000000,
     0xf0},
    {"RsqMul4", Trans::Rsq, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x3ff0000000000001, 0x400fffffffffffff,
     0xf0},
    {"SqrtOne", Trans::Sqrt, 0, 0x3ff0000000000000, 0x3ff0000004000000, 0x30},
    {"SqrtApproximation", Trans::Sqrt, 0, 0x3fdfffffffffffff, 0x3fe6a09e5fba0000, 0xc0},
    {"SqrtNegative", Trans::Sqrt, 0, 0xbff0000000000000, 0xfff8000000000000, 0xc0},
    {"SqrtNegativeSubnormalC0", Trans::Sqrt, 0, 0x800fffffffffffff, 0xfff8000000000000, 0xc0},
    {"SqrtNegativeSubnormal30", Trans::Sqrt, 0, 0x800fffffffffffff, 0x8000000000000000, 0x30},
    {"SqrtDiv2", Trans::Sqrt, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0x400921fb54442d18,
     0x3fec5bf895180000, 0xf0},
    {"SqrtClampSubnormal", Trans::Sqrt, RJ_INTERNAL_ARITH_ALU_CLAMP, 0x002d3fe0d72f3af5,
     0x200e9807c4200000, 0xf0},
};

// gfx1100 lanes with IEEE clear: signaling NaNs pass through unquieted, and
// kept output denormals disable OMOD.
const Captured gfx11_lanes[] = {
    {"RcpSignalingNan", Trans::Rcp, 0, 0x7ff4000012345678, 0x7ff4000012345678, 0x00},
    {"RcpLowFractionBits", Trans::Rcp, 0, 0x3ff0000000000001, 0x3fefffffffffffff, 0xf0},
    {"RcpApproximation", Trans::Rcp, 0, 0xc128975800000000, 0xbeb4d20a27080000, 0x00},
    {"RcpDiv2", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0xd4e86ac4255b6895, 0xaae4f80d140c0000,
     0x00},
    {"RcpDiv2KeptDenormals", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0xd4e86ac4255b6895,
     0xaaf4f80d140c0000, 0xf0},
    {"RsqApproximation", Trans::Rsq, 0, 0x3e5eefe7dc2ef85f, 0x40b703488cf00000, 0x00},
    {"RsqMul4", Trans::Rsq, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x41617baee1da94f1, 0x3f55a57930560000,
     0x00},
    {"RsqMul4KeptDenormals", Trans::Rsq, RJ_INTERNAL_ARITH_ALU_OMOD_4, 0x41617baee1da94f1,
     0x3f35a57930560000, 0xf0},
    {"SqrtSignalingNan", Trans::Sqrt, 0, 0x7ff4000012345678, 0x7ff4000012345678, 0xf0},
    {"SqrtApproximation", Trans::Sqrt, 0, 0x430fc0b20d0953d4, 0x417fe0494b5c0000, 0x00},
    {"SqrtClampNan", Trans::Sqrt, RJ_INTERNAL_ARITH_ALU_CLAMP, 0x7ff0000000000001, 0, 0x00},
};

template <int Lanes>
using Call = int (*)(uint64_t, WaveMask<Lanes>, uint64_t, uint32_t *const *,
                     const uint32_t *const *, uint32_t *);

template <int Lanes> struct Calls {
  Call<Lanes> rcp, rsq, sqrt;
  Call<Lanes> operator[](Trans op) const {
    return op == Trans::Rcp ? rcp : op == Trans::Rsq ? rsq : sqrt;
  }
};

constexpr Calls<32> gfx12_w32{rj_internal_arith_v_rcp_f64_w32_gfx12,
                              rj_internal_arith_v_rsq_f64_w32_gfx12,
                              rj_internal_arith_v_sqrt_f64_w32_gfx12};
constexpr Calls<64> gfx12_w64{rj_internal_arith_v_rcp_f64_w64_gfx12,
                              rj_internal_arith_v_rsq_f64_w64_gfx12,
                              rj_internal_arith_v_sqrt_f64_w64_gfx12};
constexpr Calls<32> gfx11_w32{rj_internal_arith_v_rcp_f64_w32, rj_internal_arith_v_rsq_f64_w32,
                              rj_internal_arith_v_sqrt_f64_w32};
constexpr Calls<64> gfx11_w64{rj_internal_arith_v_rcp_f64_w64, rj_internal_arith_v_rsq_f64_w64,
                              rj_internal_arith_v_sqrt_f64_w64};

template <int Lanes, size_t N>
void check_captured(const Calls<Lanes> &calls, const Captured (&lanes)[N]) {
  for (const Captured &c : lanes) {
    SCOPED_TRACE(c.name);
    for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
      for (uint64_t semantics : {RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                                 RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT}) {
        Registers<4, Lanes> r;
        for (int lane = 0; lane < Lanes; ++lane) {
          rocjitsu::arith::test::write_fp(r.v, lane, 64, c.input);
        }
        ASSERT_EQ(calls[c.op](cpu | semantics | guest_flags(c.mode), ~WaveMask<Lanes>(0),
                              c.modifiers, r.v + 2, r.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < Lanes; ++lane) {
          ASSERT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, lane, 64), c.expected)
              << cpu << '/' << semantics << '/' << lane;
        }
      }
    }
  }
}
} // namespace

// Exact semantics reproduce captured gfx1201 lanes.
TEST(FpTransF64Gfx12, CapturedLanes) {
  check_captured(gfx12_w32, gfx12_lanes);
  check_captured(gfx12_w64, gfx12_lanes);
}

// Exact semantics reproduce captured gfx1100 lanes.
TEST(FpTransF64Gfx11, CapturedLanes) {
  check_captured(gfx11_w32, gfx11_lanes);
  check_captured(gfx11_w64, gfx11_lanes);
}

// MI350X (gfx950) matches the captured TRANS-unit lanes, qualifies bit_exact_strict and
// bit_exact_strict_with_fp_status (including active mul:2 and div:2), and guards uncaptured mul:4.
TEST(FpTransF64Gfx950, CapturedLanesAndQualification) {
  constexpr Calls<32> gfx950_w32{rj_internal_arith_v_rcp_f64_w32_gfx950,
                                 rj_internal_arith_v_rsq_f64_w32_gfx950,
                                 rj_internal_arith_v_sqrt_f64_w32_gfx950};
  constexpr Calls<64> gfx950_w64{rj_internal_arith_v_rcp_f64_w64_gfx950,
                                 rj_internal_arith_v_rsq_f64_w64_gfx950,
                                 rj_internal_arith_v_sqrt_f64_w64_gfx950};
  const Captured mi350x_lanes[] = {
      {"RcpSignalingNan", Trans::Rcp, 0, 0x7ff4000012345678, 0x7ff4000012345678, 0x00},
      {"RcpSubnormalSourceF0", Trans::Rcp, 0, 0x000fffffffffffff, 0x7fd000000af80000, 0xf0},
      {"RcpSubnormalSource00", Trans::Rcp, 0, 0x000fffffffffffff, 0x7ff0000000000000, 0x00},
      {"RcpDiv2Active", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0xd4e86ac4255b6895,
       0xaae4f80d140c0000, 0x00},
      {"RcpDiv2KeptDenormals", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_HALF, 0xd4e86ac4255b6895,
       0xaaf4f80d140c0000, 0xf0},
      {"RcpMul2Active", Trans::Rcp, RJ_INTERNAL_ARITH_ALU_OMOD_2, 0x4000000000000000,
       0x3ff0000000000000, 0x00},
      {"RsqSubnormalSourceF0", Trans::Rsq, 0, 0x000fffffffffffff, 0x5fe00000019e0000, 0xf0},
      {"RsqSubnormalSource00", Trans::Rsq, 0, 0x000fffffffffffff, 0x7ff0000000000000, 0x00},
      {"RsqNegative", Trans::Rsq, 0, 0xbff0000000000000, 0xfff8000000000000, 0xc0},
      {"SqrtSignalingNan", Trans::Sqrt, 0, 0x7ff4000012345678, 0x7ff4000012345678, 0xf0},
      {"SqrtNegative", Trans::Sqrt, 0, 0xbff0000000000000, 0xfff8000000000000, 0xc0},
      {"SqrtClampNan", Trans::Sqrt, RJ_INTERNAL_ARITH_ALU_CLAMP, 0x7ff0000000000001, 0, 0x00},
  };
  check_captured(gfx950_w32, mi350x_lanes);
  check_captured(gfx950_w64, mi350x_lanes);
  for (uint64_t cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t m3 = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS |
                        RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
    Registers<4, 64> r;
    // RCP_F64(0.0) -> +Inf, DIV0 (0x04), muted by DX10_CLAMP, CLAMP, OMOD_2, and OMOD_HALF.
    rocjitsu::arith::test::write_fp(r.v, 0, 64, 0ULL);
    uint32_t status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_rcp_f64_w64_gfx950(m3, 1ULL, 0, r.v + 2, r.v, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, 0, 64), 0x7ff0000000000000ULL);
    EXPECT_EQ(status, 0x84U);

    status = 0x80U;
    ASSERT_EQ(
        rj_internal_arith_v_rcp_f64_w64_gfx950(m3 & ~uint64_t(RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF),
                                               1ULL, 0, r.v + 2, r.v, &status),
        RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, 0, 64), 0x7ff0000000000000ULL);
    EXPECT_EQ(status, 0x80U);

    for (uint64_t mod :
         {uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
          uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
      status = 0x80U;
      ASSERT_EQ(
          rj_internal_arith_v_rcp_f64_w32_gfx950(m3 | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                                                 1U, mod, r.v + 2, r.v, &status),
          RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(status, 0x80U);
    }

    // RSQ_F64(-1.0) and SQRT_F64(-1.0) raise INVALID (0x01); exact subnormal 2^-1024 raises
    // INPUT_DENORM (0x02 -> 0x83), while max subnormal also raises INEXACT (0x22 -> 0xa3).
    rocjitsu::arith::test::write_fp(r.v, 0, 64, 0xbff0000000000000ULL);
    rocjitsu::arith::test::write_fp(r.v, 1, 64, 0x0004000000000000ULL);
    rocjitsu::arith::test::write_fp(r.v, 2, 64, 0x000fffffffffffffULL);
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_rsq_f64_w64_gfx950(m3, 3ULL, 0, r.v + 2, r.v, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x83U);
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_sqrt_f64_w32_gfx950(m3, 3U, 0, r.v + 2, r.v, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x83U);
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_rsq_f64_w64_gfx950(m3, 5ULL, 0, r.v + 2, r.v, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0xa3U);
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_sqrt_f64_w32_gfx950(m3, 5U, 0, r.v + 2, r.v, &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0xa3U);

    // Null trapsts is rejected on active lanes in mode 3; uncaptured OMOD_4 rejects active strict
    // modes and mode 3 when gated off.
    EXPECT_EQ(rj_internal_arith_v_rcp_f64_w32_gfx950(m3, 1U, 0, r.v + 2, r.v, nullptr),
              RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS);
    EXPECT_EQ(rj_internal_arith_v_rcp_f64_w32_gfx950(
                  cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                      RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                  1U, RJ_INTERNAL_ARITH_ALU_OMOD_4, r.v + 2, r.v, nullptr),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
    EXPECT_EQ(rj_internal_arith_v_rcp_f64_w32_gfx950(m3 | RJ_INTERNAL_ARITH_FP_IEEE_MODE, 1U,
                                                     RJ_INTERNAL_ARITH_ALU_OMOD_4, r.v + 2, r.v,
                                                     &status),
              RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);

    // Active FP64 mul:2 and div:2 are restricted in both strict modes to RNE (e.g. MODE=0x050) or
    // input-flushed RTZ (MODE=0x00f). MODE=0x05a (RDN, inputs preserved) and MODE=0x05f (RTZ,
    // inputs preserved) reject active scaling without modifying destination or TRAPSTS, while
    // inactive modifiers under directed rounding (MODE=0x0da or 0x25a) still succeed and suppress
    // TRAPSTS in mode 3.
    rocjitsu::arith::test::write_fp(r.v, 0, 64, 0x0008000000000000ULL);
    for (uint32_t uncaptured_mode : {0x05aU, 0x05fU}) {
      for (uint64_t mod :
           {uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
        for (uint64_t sem :
             {uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT),
              uint64_t(RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS)}) {
          rocjitsu::arith::test::write_fp(r.v + 2, 0, 64, 0xdeadbeefdeadbeefULL);
          status = 0x80U;
          EXPECT_EQ(rj_internal_arith_v_rcp_f64_w64_gfx950(cpu | sem | guest_flags(uncaptured_mode),
                                                           1ULL, mod, r.v + 2, r.v, &status),
                    RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
          EXPECT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, 0, 64), 0xdeadbeefdeadbeefULL);
          EXPECT_EQ(status, 0x80U);
        }
      }
    }
    for (uint32_t captured_mode : {0x00fU, 0x050U}) {
      status = 0x80U;
      ASSERT_EQ(rj_internal_arith_v_rcp_f64_w64_gfx950(m3 | guest_flags(captured_mode), 1ULL,
                                                       RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 2, r.v,
                                                       &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, 0, 64), 0x7ff0000000000000ULL);
      EXPECT_EQ(status, 0x80U);
    }
    for (uint32_t inactive_mode : {0x0daU, 0x25aU}) {
      status = 0x80U;
      ASSERT_EQ(rj_internal_arith_v_rcp_f64_w64_gfx950(m3 | guest_flags(inactive_mode), 1ULL,
                                                       RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 2, r.v,
                                                       &status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(rocjitsu::arith::test::read_fp(r.v + 2, 0, 64), 0x7fe0000000000000ULL);
      EXPECT_EQ(status, 0x80U);
    }
    rocjitsu::arith::test::write_fp(r.v, 0, 64, 0ULL);
    status = 0x80U;
    ASSERT_EQ(rj_internal_arith_v_rcp_f64_w64_gfx950(m3 | guest_flags(0x25aU), 1ULL,
                                                     RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 2, r.v,
                                                     &status),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(status, 0x80U);

    // Passing non-null trapsts in Loose (and modes 1-2) must not bypass SIMD or touch trapsts.
    Registers<6, 64> simd_r;
    for (int lane = 0; lane < 64; ++lane) {
      rocjitsu::arith::test::write_fp(simd_r.v, lane, 64, 0x4008000000000000ULL);
    }
    for (Trans op : {Trans::Rcp, Trans::Rsq, Trans::Sqrt}) {
      uint32_t loose_status = 0xa5a55a5aU;
      ASSERT_EQ(gfx950_w64[op](cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, ~uint64_t{0}, 0,
                               simd_r.v + 2, simd_r.v, nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      ASSERT_EQ(gfx950_w64[op](cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, ~uint64_t{0}, 0,
                               simd_r.v + 4, simd_r.v, &loose_status),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ(loose_status, 0xa5a55a5aU);
      for (int lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(rocjitsu::arith::test::read_fp(simd_r.v + 4, lane, 64),
                  rocjitsu::arith::test::read_fp(simd_r.v + 2, lane, 64));
      }
    }
  }
}

TEST(FpNativeMathCdna, Arithmetic) {
  using namespace rocjitsu::arith::test;
  for (auto call :
       {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250}) {
    check_loose_unary_f64<32>(
        call, [](double x) { return 1.0 / x; }, call == rj_internal_arith_v_rcp_f64_w32_gfx1250,
        false,
        /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
        /*reports_fract=*/false,
        /*positive_normal_best_effort_rtol=*/call == rj_internal_arith_v_rcp_f64_w32_gfx942
            ? 1e-7
            : 1e-14);
  }
  for (auto call :
       {rj_internal_arith_v_rsq_f64_w32_gfx942, rj_internal_arith_v_rsq_f64_w32_gfx1250}) {
    check_loose_unary_f64<32>(
        call, [](double x) { return 1.0 / std::sqrt(x); },
        call == rj_internal_arith_v_rsq_f64_w32_gfx1250, false,
        /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
        /*reports_fract=*/false,
        /*positive_normal_best_effort_rtol=*/call == rj_internal_arith_v_rsq_f64_w32_gfx942
            ? 1e-7
            : 1e-14);
  }
  for (auto call :
       {rj_internal_arith_v_sqrt_f64_w32_gfx942, rj_internal_arith_v_sqrt_f64_w32_gfx1250}) {
    check_loose_unary_f64<32>(
        call, [](double x) { return std::sqrt(x); },
        call == rj_internal_arith_v_sqrt_f64_w32_gfx1250, false,
        /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
        /*reports_fract=*/false,
        /*positive_normal_best_effort_rtol=*/call == rj_internal_arith_v_sqrt_f64_w32_gfx942
            ? 1e-7
            : 1e-14);
  }
  check_loose_unary_f64<64>(
      rj_internal_arith_v_rcp_f64_w64_gfx942, [](double x) { return 1.0 / x; }, false, false,
      /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
      /*reports_fract=*/false,
      /*positive_normal_best_effort_rtol=*/1e-7);
  check_loose_unary_f64<64>(
      rj_internal_arith_v_rsq_f64_w64_gfx942, [](double x) { return 1.0 / std::sqrt(x); }, false,
      false,
      /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
      /*reports_fract=*/false,
      /*positive_normal_best_effort_rtol=*/1e-7);
  check_loose_unary_f64<64>(
      rj_internal_arith_v_sqrt_f64_w64_gfx942, [](double x) { return std::sqrt(x); }, false, false,
      /*accepts_exact=*/false, /*reports_integral=*/false, /*frexp=*/false,
      /*reports_fract=*/false,
      /*positive_normal_best_effort_rtol=*/1e-7);
  // OMOD uses the inherited scale-then-flush order, including a subnormal
  // reciprocal promoted to a normal value. Guest rounding does not alter this
  // core.
  for (uint64_t cpu : supported_cpu_levels()) {
    for (auto call :
         {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250}) {
      for (double x : {0x1.8p1022, -0x1.8p1022, 0x1.8p1023, -0x1.8p1023, -0.0}) {
        Registers<4, 32> r;
        write_fp(r.v, 0, 64, fp_bits(x, 64));
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                               RJ_INTERNAL_ARITH_FP_ROUND_DOWN;
        ASSERT_EQ(call(flags, 1, RJ_INTERNAL_ARITH_ALU_OMOD_2, r.v + 2, r.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        double expected = (1.0 / x) * 2.0;
        if (std::fpclassify(expected) == FP_SUBNORMAL || expected == 0) {
          expected = 0;
        }
        EXPECT_EQ(read_fp(r.v + 2, 0, 64), fp_bits(expected, 64));
      }
    }
  }
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (auto call :
           {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250,
            rj_internal_arith_v_rsq_f64_w32_gfx942, rj_internal_arith_v_rsq_f64_w32_gfx1250,
            rj_internal_arith_v_sqrt_f64_w32_gfx942, rj_internal_arith_v_sqrt_f64_w32_gfx1250}) {
        Registers<6, 32> r;
        write_fp(r.v, 0, 64, 0x7fe8000000000000ULL); // Reciprocal is subnormal.
        write_fp(r.v, 1, 64, 0x0008000000000000ULL); // Subnormal core input.
        uint32_t status = 0x80000000U;
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE, 3, 0, r.v + 2, r.v, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                           RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                           RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
                       3, 0, r.v + 4, r.v, &status),
                  RJ_INTERNAL_ARITH_SUCCESS);
        for (int lane = 0; lane < 2; ++lane) {
          const bool reciprocal = call == rj_internal_arith_v_rcp_f64_w32_gfx942 ||
                                  call == rj_internal_arith_v_rcp_f64_w32_gfx1250;
          uint64_t expected = read_fp(r.v + 2, lane, 64);
          if (lane == 1) {
            const bool root = call == rj_internal_arith_v_sqrt_f64_w32_gfx942 ||
                              call == rj_internal_arith_v_sqrt_f64_w32_gfx1250;
            expected = root ? 0 : 0x7ff0000000000000ULL;
          } else if (reciprocal && (expected & 0x7ff0000000000000ULL) == 0) {
            expected &= 0x8000000000000000ULL;
          }
          EXPECT_EQ(read_fp(r.v + 4, lane, 64), expected);
        }
        EXPECT_EQ(status, 0x80000000U);
      }
    }
  }
}

TEST(FpNativeMathCdna, Gfx942BestEffortUsesTransResult) {
  using namespace rocjitsu::arith::test;
  constexpr unsigned lane = 36;
  const auto operations = {rj_internal_arith_v_rcp_f64_w64_gfx942,
                           rj_internal_arith_v_rsq_f64_w64_gfx942,
                           rj_internal_arith_v_sqrt_f64_w64_gfx942};
  constexpr uint64_t expected[] = {0x3fd5555554000000ULL, 0x3fe279a744000000ULL,
                                   0x3ffbb67aec000000ULL};
  for (uint64_t cpu : supported_cpu_levels()) {
    Registers<4, 64> registers;
    // The TRANS approximation of sqrt(1.0) can exceed 1.0 before CLAMP.
    constexpr uint64_t best_effort = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT;
    const uint64_t one = fp_bits(1.0, 64);
    write_fp(registers.v, lane, 64, one);
    ASSERT_EQ(rj_internal_arith_v_sqrt_f64_w64_gfx942(cpu | best_effort, uint64_t{1} << lane,
                                                      RJ_INTERNAL_ARITH_ALU_CLAMP, registers.v + 2,
                                                      registers.v, nullptr),
              RJ_INTERNAL_ARITH_SUCCESS);
    EXPECT_EQ(read_fp(registers.v + 2, lane, 64), one);

    unsigned operation = 0;
    for (auto call : operations) {
      constexpr struct {
        double input;
        uint32_t mode;
        uint64_t guest_flags;
      } cases[] = {
          {3.0, 0, 0},
          {3.0, RJ_INTERNAL_ARITH_ALU_ABS_A, 0},
          {-3.0, RJ_INTERNAL_ARITH_ALU_ABS_A, 0},
          {-3.0, RJ_INTERNAL_ARITH_ALU_NEG_A, 0},
          {3.0, RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_FP_IEEE_MODE},
          {3.0, RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
          {-3.0, RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_CLAMP, 0},
      };
      for (const auto [input, mode, guest_flags] : cases) {
        write_fp(registers.v, lane, 64, fp_bits(input, 64));
        ASSERT_EQ(call(cpu | guest_flags | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                       uint64_t{1} << lane, mode, registers.v + 2, registers.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        const uint64_t result = operation == 2 && (mode & RJ_INTERNAL_ARITH_ALU_CLAMP)
                                    ? fp_bits(1.0, 64)
                                    : expected[operation];
        EXPECT_EQ(read_fp(registers.v + 2, lane, 64), result) << input << ':' << mode;
      }
      ++operation;
    }
  }
}

TEST(FpNativeMathCdna, CpuPaths) {
  using namespace rocjitsu::arith::test;
  const uint64_t inputs[] = {0x3ff8000000000000ULL, 1,
                             0x7fefffffffffffffULL, 0x8000000000000000ULL,
                             0x7ff0000000000000ULL, 0x7ff0000000001234ULL,
                             0xc010000000000000ULL};
  for (auto call :
       {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250,
        rj_internal_arith_v_rsq_f64_w32_gfx942, rj_internal_arith_v_rsq_f64_w32_gfx1250,
        rj_internal_arith_v_sqrt_f64_w32_gfx942, rj_internal_arith_v_sqrt_f64_w32_gfx1250}) {
    const uint64_t modes[] = {0, RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_OMOD_2,
                              RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
                                  RJ_INTERNAL_ARITH_ALU_CLAMP};
    for (uint64_t mode : modes) {
      {
        for (uint64_t ieee : {uint64_t(0), RJ_INTERNAL_ARITH_FP_IEEE_MODE}) {
          const uint64_t flags = RJ_INTERNAL_ARITH_SEMANTICS_LOOSE | ieee |
                                 RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                 RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                 RJ_INTERNAL_ARITH_FP_ROUND_UP;
          Registers<6, 32> r;
          for (int lane = 0; lane < 32; ++lane) {
            write_fp(r.v, lane, 64, inputs[lane % 7]);
          }
          ASSERT_EQ(call(flags, ~0U, mode, r.v + 2, r.v, nullptr), RJ_INTERNAL_ARITH_SUCCESS);
          for (uint64_t cpu : supported_cpu_levels()) {
            ASSERT_EQ(call(flags | cpu, ~0U, mode, r.v + 4, r.v, nullptr),
                      RJ_INTERNAL_ARITH_SUCCESS);
            for (int lane = 0; lane < 32; ++lane) {
              const uint64_t expected = read_fp(r.v + 2, lane, 64);
              const uint64_t actual = read_fp(r.v + 4, lane, 64);
              if (std::isnan(fp_value(expected, 64)) && lane % 7 != 5) {
                EXPECT_TRUE(std::isnan(fp_value(actual, 64)));
              } else {
                EXPECT_EQ(actual, expected) << cpu << ':' << mode << ':' << lane;
              }
            }
          }
        }
      }
    }
  }
}

// CDNA's native-double model honors reciprocal output flushing and SQRT's IEEE
// NaN rule.
TEST(FpNativeF64Cdna, OutputDenormalsAndSignalingNan) {
  using namespace rocjitsu::arith::test;
  for (auto cpu : supported_cpu_levels()) {
    for (bool ieee : {false, true}) {
      Registers<4, 32> r;
      r.v[0][0] = 1;
      r.v[1][0] = 0x7ff40000U;
      for (auto call :
           {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rsq_f64_w32_gfx942,
            rj_internal_arith_v_sqrt_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250,
            rj_internal_arith_v_rsq_f64_w32_gfx1250, rj_internal_arith_v_sqrt_f64_w32_gfx1250}) {
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                           (ieee ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0),
                       1, 0, r.v + 2, r.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[2][0], 1U);
        const bool gfx1250 = call == rj_internal_arith_v_rcp_f64_w32_gfx1250 ||
                             call == rj_internal_arith_v_rsq_f64_w32_gfx1250 ||
                             call == rj_internal_arith_v_sqrt_f64_w32_gfx1250;
        EXPECT_EQ(r.v[3][0], ieee || gfx1250 ? 0x7ffc0000U : 0x7ff40000U);
      }
    }
    for (bool flush : {false, true}) {
      Registers<4, 32> r;
      r.v[0][0] = 0;
      r.v[1][0] = 0x7fe00000U; // 2^1023, whose reciprocal is subnormal.
      for (auto call :
           {rj_internal_arith_v_rcp_f64_w32_gfx942, rj_internal_arith_v_rcp_f64_w32_gfx1250}) {
        ASSERT_EQ(call(cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT |
                           (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0),
                       1, 0, r.v + 2, r.v, nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        EXPECT_EQ(r.v[2][0], 0U);
        EXPECT_EQ(r.v[3][0], flush ? 0U : 0x00080000U);
      }
    }
  }
}

namespace {
// Match the inherited host-double core, retaining source NaNs and positive
// invalid root NaNs.
double legacy_native_reference(double x, int operation) {
  if (std::isnan(x)) {
    return x;
  }
  if (operation && x < 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return operation == 0 ? 1.0 / x : operation == 1 ? 1.0 / std::sqrt(x) : std::sqrt(x);
}

// Exercise raw denormals, payloads, guest output policy and overlap on every
// CPU level.
template <int Lanes, typename Call> void check_legacy_native_f64(Call call, int operation) {
  using namespace rocjitsu::arith::test;
  check_loose_unary_f64<Lanes>(
      call, [&](double x) { return legacy_native_reference(x, operation); }, false,
      /*check_omod=*/true, /*accepts_exact=*/false);
  constexpr uint64_t bits[] = {0,
                               0x8000000000000000ULL,
                               1,
                               0x8000000000000001ULL,
                               0x000fffffffffffffULL,
                               0x0010000000000000ULL,
                               0x7fefffffffffffffULL,
                               0x7ff0000000000000ULL,
                               0xfff0000000000000ULL,
                               0x7ff0123456789abcULL,
                               0xfff8abcdef012345ULL,
                               0x3ff8000000000000ULL,
                               0xc010000000000000ULL,
                               0xbff8000000000000ULL,
                               0x4000000000000000ULL,
                               0x4010000000000000ULL};
  Registers<6, Lanes> input;
  for (int lane = 0; lane < Lanes; ++lane) {
    write_fp(input.v, lane, 64, bits[lane % int(std::size(bits))]);
  }
  for (uint64_t cpu : supported_cpu_levels()) {
    {
      for (int scenario = 0; scenario < 16; ++scenario) {
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE |
                               (scenario & 1 ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                               (scenario & 2 ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                               (scenario & 4 ? RJ_INTERNAL_ARITH_FP_IEEE_MODE : 0) |
                               (scenario & 8 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
                               (uint64_t(scenario % 4) << 24);
        const uint32_t mode = uint32_t(scenario % 4) << 6 |
                              (scenario & 8 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0) |
                              (scenario & 4 ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0);
        const uint64_t exec_mask = Lanes == 64 ? 0x800000038000ffffULL : 0x8000ffffULL;
        for (int aliasing_offset : {0, 1, 3}) {
          SCOPED_TRACE(::testing::Message() << operation << ':' << Lanes << ':' << cpu << ':'
                                            << RJ_INTERNAL_ARITH_SEMANTICS_LOOSE << ':' << scenario
                                            << ':' << aliasing_offset);
          auto actual = input;
          uint32_t status = 0x100;
          ASSERT_EQ(call(flags, exec_mask, mode, actual.v + aliasing_offset, actual.v, &status),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x100U);
          actual.expect_preserved(input, aliasing_offset, 2);
          for (int lane = 0; lane < Lanes; ++lane) {
            uint64_t expected = read_fp(input.v + aliasing_offset, lane, 64);
            if (exec_mask >> lane & 1) {
              const uint64_t source =
                  read_fp(input.v, lane, 64) ^
                  (mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? 0x8000000000000000ULL : 0);
              double value = legacy_native_reference(std::bit_cast<double>(source), operation);
              if ((flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) &&
                  (source & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) {
                value = std::bit_cast<double>(source | 0x0008000000000000ULL);
              }
              const unsigned omod = (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE) ||
                                            !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)
                                        ? 0
                                        : unsigned((mode >> 6) & 3);
              if (omod) {
                value *= omod == 3 ? 0.5 : double(1U << omod);
                if (!(std::bit_cast<uint64_t>(value) & 0x7ff0000000000000ULL)) {
                  value = 0;
                }
              }
              if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
                  (!(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) || !std::isnan(value))) {
                value = !(value > 0) ? 0 : std::min(value, 1.0);
              }
              expected = std::bit_cast<uint64_t>(value);
            }
            EXPECT_EQ(read_fp(actual.v + aliasing_offset, lane, 64), expected) << lane;
          }
        }
      }
    }
  }
}
} // namespace

// Check older host-double reciprocal and its uniform API contract.
TEST(FpRcpF64W32Gfx908, Arithmetic) {
  check_legacy_native_f64<32>(rj_internal_arith_v_rcp_f64_w32_gfx908, 0);
}
// Check the same reciprocal contract across both Wave64 halves.
TEST(FpRcpF64W64Gfx908, Arithmetic) {
  check_legacy_native_f64<64>(rj_internal_arith_v_rcp_f64_w64_gfx908, 0);
}
// Check inherited reciprocal square root, special values and raw denormals.
TEST(FpRsqF64W32Gfx908, Arithmetic) {
  check_legacy_native_f64<32>(rj_internal_arith_v_rsq_f64_w32_gfx908, 1);
}
// Check Wave64 reciprocal square root and cross-word register overlap.
TEST(FpRsqF64W64Gfx908, Arithmetic) {
  check_legacy_native_f64<64>(rj_internal_arith_v_rsq_f64_w64_gfx908, 1);
}
// Check inherited square root, special values and raw denormals.
TEST(FpSqrtF64W32Gfx908, Arithmetic) {
  check_legacy_native_f64<32>(rj_internal_arith_v_sqrt_f64_w32_gfx908, 2);
}
// Check Wave64 square root and the same API/alias scenarios.
TEST(FpSqrtF64W64Gfx908, Arithmetic) {
  check_legacy_native_f64<64>(rj_internal_arith_v_sqrt_f64_w64_gfx908, 2);
}

// MODE 0xf0, zero seed on gfx1201. Swapped source and destination words
// exercise the physical two-VGPR alias in the upper half of Wave64.
TEST(FpTransF64W64, ReciprocalBoundaryCauses) {
  struct Case {
    bool rsq;
    uint64_t input, result;
    uint32_t causes;
  };
  const Case cases[] = {
      {false, 1, 0x7ff0000000000000ull, 0x2a},
      {false, 0x7fefffffffffffffull, 0x0004000000000001ull, 0x30},
      {true, 1, 0x6180000000000000ull, 0x02},
      {true, 2, 0x6176a09e60000000ull, 0x22},
      {true, 0xbff0000000000000ull, 0xfff8000000000000ull, 0x01},
  };
  for (auto cpu : rocjitsu::arith::test::supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (const auto &c : cases) {
      uint32_t lo[64]{}, hi[64]{};
      lo[63] = uint32_t(c.input);
      hi[63] = uint32_t(c.input >> 32);
      const uint32_t *a[] = {lo, hi};
      uint32_t *d[] = {hi, lo};
      uint32_t status = 0x80;
      auto call =
          c.rsq ? rj_internal_arith_v_rsq_f64_w64_gfx12 : rj_internal_arith_v_rcp_f64_w64_gfx12;
      ASSERT_EQ(call(cpu | policy, 1ull << 63, 0, d, a, &status), RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ((uint64_t(lo[63]) << 32) | hi[63], c.result);
      EXPECT_EQ(status, 0x80 | c.causes);
    }
  }
}
