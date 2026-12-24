// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tests for exponent-selected pieces of 2/pi for trigonometric range reduction.

#include "common/contracts.h"
#include "common/cpu.h"
#include "common/dpp_reference.h"
#include "common/integer.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "rj_arith/detail/rj_arith_math.h"
#include <algorithm>
#include <bit>
#include <cmath>

namespace {
using namespace rocjitsu::arith::test;

// Inherited independent PREOP reference: extract a 53-bit window of 2/pi,
// then use wider arithmetic for construction and scaling. The host uses
// nearest-even rounding with denormals preserved.
uint64_t reference(int exponent, unsigned selector, unsigned mode, unsigned guest,
                   bool gfx12 = false) {
  constexpr char digits[] = "a2f9836e4e441529fc2757d1f534ddc0db6295993c439041fe5163abdebb"
                            "c561b7246e3a424dd2e006492eea09d1921cfe1deb1cb129a73ee88235f5"
                            "2ebb4484e99c7026b45f7e413991d639835339f49c845f8bbdf9283b1ff8"
                            "97ffde05980fef2f118b5a0a6d1f6d367ecf27cb09b74f463f669e5fea2d"
                            "7527bac7ebe5f17b3d0739f78a5292ea6bfb5fb11f8d5d0856033046fc7b6babf0";
  int shift = 53 * int(selector & 31) + (exponent > 1077 ? exponent - 1077 : 0);
  uint64_t segment = 0;
  for (int i = 0; i < 53; ++i) {
    int bit = shift + i;
    unsigned nibble = 0;
    if (bit < 1184) {
      char c = digits[bit / 4];
      nibble = c <= '9' ? c - '0' : c - 'a' + 10;
    }
    segment = (segment << 1) | ((nibble >> (3 - bit % 4)) & 1);
  }
  long double unrounded =
      std::ldexp(static_cast<long double>(segment), -53 - shift + (exponent >= 1968 ? 128 : 0));
  double value = static_cast<double>(unrounded);
  if (static_cast<long double>(value) > unrounded) {
    value = std::nextafter(value, 0.0);
  }
  unsigned omod = (mode >> 6) & 3;
  if (!gfx12 && (!(guest & 2) || (guest & 4))) {
    omod = 0;
  }
  if (omod) {
    if (std::fpclassify(value) == FP_SUBNORMAL) {
      value = 0;
    }
    value = static_cast<double>(
        std::ldexp(static_cast<long double>(value), omod == 3 ? -1 : int(omod)));
    if (std::fpclassify(value) == FP_SUBNORMAL) {
      value = 0;
    }
  }
  if ((guest & 2) && std::fpclassify(value) == FP_SUBNORMAL) {
    value = 0;
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
    value = std::min(value, 1.0);
  }
  return std::bit_cast<uint64_t>(value);
}

// Check TRIG_PREOP results across selectors, gfx policies, and aliases for the supplied entry
// point.
template <int Lanes, bool Gfx12, typename Call>
void check_preop_inputs(Call call, bool high_banks) {
  Registers<5, Lanes> input;
  std::minstd_rand random;
  // The broad sweep reaches all 32 selectors with distinct Wave64 halves.
  // The high-bank pass preserves the original Wave32 exponents and rotates
  // the upper half's selectors, keeping nonzero results that expose bank reuse.
  for (int lane = 0; lane < Lanes; ++lane) {
    input.v[0][lane] = random_word(random);
    input.v[1][lane] = (uint32_t((1023 + (high_banks ? lane % 32 : lane) * 33) % 2048) << 20) |
                       (random_word(random) & 0x800fffffU);
    input.v[2][lane] =
        uint32_t(high_banks ? (lane % 32 + lane / 32) % 7 : (lane * 7 + 3) % 32) | 0xdeadbee0U;
  }
  for (auto cpu : supported_cpu_levels()) {
    for (auto semantics : semantics_modes()) {
      for (int scenario = 0; scenario < 32; ++scenario) {
        for (int d : {0, 1, 2, 3}) {
          auto actual = input;
          auto exec_mask = exec_mask_for_case<Lanes>(scenario);
          uint64_t mode = (scenario & 1 ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0) |
                          (scenario & 2 ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0) |
                          (uint64_t((scenario >> 2) & 3) << 6) |
                          (scenario & 16 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0);
          uint32_t status = 0x80000000U;
          ASSERT_EQ(
              call(cpu | semantics, exec_mask, mode, actual.v + d, actual.v, actual.v[2], &status),
              RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ(status, 0x80000000U);
          // Source signs and fractions are irrelevant. The inherited table
          // oracle accounts for architecture-specific precision and OMOD.
          for (int lane = 0; lane < Lanes; ++lane) {
            for (int word = 0; word < 2; ++word) {
              uint64_t expected = reference((input.v[1][lane] >> 20) & 2047, input.v[2][lane],
                                            uint32_t(mode), 0, Gfx12);
              EXPECT_EQ(actual.v[d + word][lane], ((exec_mask >> lane) & 1)
                                                      ? uint32_t(expected >> (32 * word))
                                                      : input.v[d + word][lane]);
            }
          }
          actual.expect_preserved(input, d, 2);
        }
      }
    }
  }
  auto actual = input;
  expect_invalid_flags(
      [&](auto f, auto m) {
        uint32_t status = 123;
        int error = call(f, WaveMask<Lanes>(~WaveMask<Lanes>(0)), m, actual.v + 3, actual.v,
                         actual.v[2], &status);
        actual.expect_preserved(input, 0, 0);
        EXPECT_EQ(status, 123U);
        return error;
      },
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
          RJ_INTERNAL_ARITH_ALU_CLAMP);
}

// Keep the all-selector sweep and a nonzero high-bank pass: shared-bank bugs
// must not hide behind zero results in the out-of-table selector cases.
template <int Lanes, bool Gfx12, typename Call> void check_preop(Call call) {
  check_preop_inputs<Lanes, Gfx12>(call, false);
  check_preop_inputs<Lanes, Gfx12>(call, true);
}

} // namespace

// Check TRIG_PREOP results across selectors, gfx policies, and aliases.
TEST(MathTrigPreopF64W32Gfx11, Arithmetic) {
  check_preop<32, false>(rj_internal_arith_v_trig_preop_f64_w32);
}

// Check TRIG_PREOP results across selectors, gfx policies, and aliases.
TEST(MathTrigPreopF64W32Gfx12, Arithmetic) {
  check_preop<32, true>(rj_internal_arith_v_trig_preop_f64_w32_gfx12);
}

// Check TRIG_PREOP results across selectors, gfx policies, and aliases.
TEST(MathTrigPreopF64W64Gfx11, Arithmetic) {
  check_preop<64, false>(rj_internal_arith_v_trig_preop_f64_w64);
}

// Check TRIG_PREOP results across selectors, gfx policies, and aliases.
TEST(MathTrigPreopF64W64Gfx12, Arithmetic) {
  check_preop<64, true>(rj_internal_arith_v_trig_preop_f64_w64_gfx12);
}

// MI300X Wave-6 exhaustive 65,536-entry sweep: gfx942 matches the 1184-bit hardware table,
// flushes subnormal pieces under FP_FLUSH_OUTPUT_DENORMALS and before active OMOD, ignores
// FP_ROUND and DX10_CLAMP_OFF, and leaves TRAPSTS unchanged in mode 3.
TEST(MathTrigPreopF64Gfx942, ExhaustiveTableTailFlushRoundingInvarianceAndTrapsts) {
  for (auto cpu : supported_cpu_levels()) {
    for (uint64_t round : {uint64_t(0), RJ_INTERNAL_ARITH_FP_ROUND_UP,
                           RJ_INTERNAL_ARITH_FP_ROUND_DOWN, RJ_INTERNAL_ARITH_FP_ROUND_ZERO}) {
      for (uint64_t dx10 : {uint64_t(0), RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF}) {
        for (uint32_t seed_ts : {0x00U, 0x55U}) {
          const uint64_t base =
              cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS | round | dx10;
          uint32_t lo[64]{}, hi[64]{}, sel[64]{}, dlo[64]{}, dhi[64]{};
          const uint32_t *a[] = {lo, hi};
          uint32_t *d[] = {dlo, dhi};

          // Lane 0: exp=1997, sel=4 (shift=1132, spans the 1184-bit boundary -> 0x012aba10ac06608c,
          // distinguishing MI300X silicon from the 1201-bit _gfx908 0x012aba10ac06608d).
          // Lane 63: exp=1091, sel=19 (shift=1021, subnormal 0x000cf41ce7de294a when unflushed,
          // flushed to 0 under FP_FLUSH_OUTPUT_DENORMALS both without OMOD and before mul:2).
          hi[0] = 1997U << 20;
          sel[0] = 4U;
          hi[63] = 1091U << 20;
          sel[63] = 19U;
          uint32_t trapsts = seed_ts;
          ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w64_gfx942(base, 1ULL | (1ULL << 63), 0, d,
                                                                  a, sel, &trapsts),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x012aba10ac06608cULL);
          EXPECT_EQ((uint64_t(dhi[63]) << 32) | dlo[63], 0x000cf41ce7de294aULL);
          EXPECT_EQ(trapsts, seed_ts);

          // MI300X w6_p1_valu_sel_cmp v_trig_preop_f64_clamp lane 14: clamped sNaN
          // (0x7ff0000000000001, sel=0) uses only the 11-bit exponent (2047) and returns finite
          // 0x0b43dd63f5f2f8bd with TRAPSTS unchanged across both clear (0x00) and seeded (0x55)
          // initial status words.
          lo[14] = 1U;
          hi[14] = 0x7ff00000U;
          sel[14] = 0U;
          ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w64_gfx942(
                        base, 1ULL << 14, RJ_INTERNAL_ARITH_ALU_CLAMP, d, a, sel, &trapsts),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ((uint64_t(dhi[14]) << 32) | dlo[14], 0x0b43dd63f5f2f8bdULL);
          EXPECT_EQ(trapsts, seed_ts);

          // With FP_FLUSH_OUTPUT_DENORMALS and !IEEE (MODE=0x000/0x100), lane 63 flushes to 0 both
          // plain and under mul:2 (unlike legacy _gfx908 scale-before-flush 0x0019e839cfbc5294).
          for (uint64_t omod : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_2),
                                uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_4),
                                uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_HALF)}) {
            ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w64_gfx942(
                          base | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1ULL | (1ULL << 63),
                          omod, d, a, sel, &trapsts),
                      RJ_INTERNAL_ARITH_SUCCESS);
            EXPECT_EQ((uint64_t(dhi[63]) << 32) | dlo[63], 0ULL);
            EXPECT_EQ(trapsts, seed_ts);
          }

          // Wave32 active vs IEEE-gated OMOD + CLAMP with null status pointer allowed in mode 3.
          hi[0] = 1023U << 20;
          sel[0] = 0U;
          ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w32_gfx942(
                        base | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1U,
                        RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, sel, nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x3ff45f306dc9c882ULL);
          ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w32_gfx942(
                        base | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                            RJ_INTERNAL_ARITH_FP_IEEE_MODE,
                        1U, RJ_INTERNAL_ARITH_ALU_OMOD_2, d, a, sel, &trapsts),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x3fe45f306dc9c882ULL);
          ASSERT_EQ(rj_internal_arith_v_trig_preop_f64_w32_gfx942(
                        base | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1U,
                        RJ_INTERNAL_ARITH_ALU_OMOD_2 | RJ_INTERNAL_ARITH_ALU_CLAMP, d, a, sel,
                        &trapsts),
                    RJ_INTERNAL_ARITH_SUCCESS);
          EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x3ff0000000000000ULL);
          EXPECT_EQ(trapsts, seed_ts);
        }
      }
    }
  }
}

// The selector aliases the low destination, and EXEC enables only the uppermost lane.
// A silent instruction accepts a null status pointer even under explicit reporting.
TEST(TrigPreop, ReportingWithoutStatusAliasesSelectorInUpperHalf) {
  for (auto cpu : supported_cpu_levels()) {
    const uint64_t policy = RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
    for (auto call :
         {rj_internal_arith_v_trig_preop_f64_w64, rj_internal_arith_v_trig_preop_f64_w64_gfx12}) {
      uint32_t high[64]{}, selector[64]{};
      high[63] = 1023U << 20;
      selector[63] = 0xffffffe0U;
      selector[31] = 0xdeadbeefU;
      uint32_t *dest[] = {selector, high};
      const uint32_t *exponent[] = {nullptr, high}, *select[] = {selector};
      ASSERT_EQ(call(cpu | policy, UINT64_C(1) << 63, 0, dest, exponent, select[0], nullptr),
                RJ_INTERNAL_ARITH_SUCCESS);
      EXPECT_EQ((uint64_t(high[63]) << 32) | selector[63], 0x3fe45f306dc9c882ULL);
      EXPECT_EQ(selector[31], 0xdeadbeefU);
    }
  }
}
// gfx1100/gfx1201 captures pin the table tail and output flushing without OMOD.
TEST(TrigPreop, TableTailAndOutputFlushing) {
  for (auto cpu : supported_cpu_levels()) {
    for (auto call :
         {rj_internal_arith_v_trig_preop_f64_w32, rj_internal_arith_v_trig_preop_f64_w32_gfx12}) {
      uint32_t lo[32]{}, hi[32]{}, selector[32]{}, dlo[32]{}, dhi[32]{};
      const uint32_t *a[] = {lo, hi}, *b[] = {selector};
      uint32_t *d[] = {dlo, dhi};
      uint32_t status = 0;
      hi[0] = 0x7b012345;
      selector[0] = 5;
      const auto flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT;
      ASSERT_EQ(call(flags, 1, 0, d, a, b[0], &status), 0);
      EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x0000180cc1180000ULL);
      hi[0] = 0x00012345;
      selector[0] = 0x14;
      ASSERT_EQ(call(flags, 1, 0, d, a, b[0], &status), 0);
      EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0x294aULL);
      ASSERT_EQ(
          call(flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1, 0, d, a, b[0], &status), 0);
      EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0ULL);
      // OMOD also flushes this captured table-tail value, independently of MODE.
      for (auto mode : {RJ_INTERNAL_ARITH_ALU_OMOD_2, RJ_INTERNAL_ARITH_ALU_OMOD_4,
                        RJ_INTERNAL_ARITH_ALU_OMOD_HALF}) {
        ASSERT_EQ(
            call(flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1, mode, d, a, b[0], &status),
            0);
        EXPECT_EQ((uint64_t(dhi[0]) << 32) | dlo[0], 0ULL);
      }
    }
  }
}

// gfx1100 IEEE=0 capture (hw1100-noieee, MODE 0x00/0x50/0x800000): mul:2/mul:4 flush the
// subnormal table tail before scaling, as gfx1201 does; scaling it first gives 0x19e839cfbc5294.
TEST(TrigPreop, OmodFlushesSubnormalTableValueBeforeScaling) {
  const struct {
    uint64_t a;
    uint32_t selector;
    uint64_t omod;
  } cases[] = {{0x68b6bd57cfd4edafULL, 0x2c808, RJ_INTERNAL_ARITH_ALU_OMOD_2},
               {0xdb611d249dc9626bULL, 0x864c654c, RJ_INTERNAL_ARITH_ALU_OMOD_2},
               {0x4790569f07e532c1ULL, 0xdc49732, RJ_INTERNAL_ARITH_ALU_OMOD_4},
               {0x5ec2448f9d586cc9ULL, 0x1e648b, RJ_INTERNAL_ARITH_ALU_OMOD_4}};
  for (auto cpu : supported_cpu_levels()) {
    for (uint64_t input_flush : {uint64_t(0), RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS}) {
      for (const auto &sample : cases) {
        Registers<3, 64> r;
        for (int lane = 0; lane < 64; ++lane) {
          r.v[0][lane] = uint32_t(sample.a);
          r.v[1][lane] = uint32_t(sample.a >> 32);
          r.v[2][lane] = sample.selector;
        }
        const uint64_t flags = cpu | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
                               RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS | input_flush;
        for (int call = 0; call < 3; ++call) {
          SCOPED_TRACE(::testing::Message()
                       << cpu << '/' << input_flush << '/' << call << '/' << std::hex << sample.a);
          uint32_t lo[64], hi[64];
          uint32_t *d[] = {lo, hi};
          const uint32_t *a[] = {r.v[0], r.v[1]}, *b[] = {r.v[2]};
          ASSERT_EQ(call == 0   ? rj_internal_arith_v_trig_preop_f64_w32(flags, ~0U, sample.omod, d,
                                                                         a, b[0], nullptr)
                    : call == 1 ? rj_internal_arith_v_trig_preop_f64_w64(flags, ~0ULL, sample.omod,
                                                                         d, a, b[0], nullptr)
                                : rj_internal_arith_v_trig_preop_f64_w32_gfx12(
                                      flags, ~0U, sample.omod, d, a, b[0], nullptr),
                    RJ_INTERNAL_ARITH_SUCCESS);
          for (int lane = 0; lane < (call == 1 ? 64 : 32); ++lane) {
            EXPECT_EQ((uint64_t(hi[lane]) << 32) | lo[lane], 0ULL) << lane;
          }
        }
      }
    }
  }
}
