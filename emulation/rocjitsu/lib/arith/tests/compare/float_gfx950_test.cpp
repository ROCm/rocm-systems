// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Gfx950 (MI350X) masks and DX10_CLAMP-gated INVALID/INPUT_DENORM across
// all 16 predicates, including constant F/T, DPP8/DPP16, and Wave32/Wave64.
#include "common/contracts.h"
#include "common/cpu.h"
#include "common/semantics.h"
#include "common/wave.h"
#include "compare/floating_point.h"
#include "compare/helpers.h"
#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>
#include <stdint.h>

namespace {
using namespace rocjitsu::arith::test;

template <int Bits>
uint32_t expected_gfx950_pair_causes(uint64_t a, uint64_t b, bool flush, bool signaling) {
  constexpr uint64_t magnitude = (1ULL << (Bits - 1)) - 1;
  constexpr uint64_t inf = compare_infinity<Bits>();
  constexpr uint64_t quiet = compare_quiet_bit<Bits>();
  a &= magnitude;
  b &= magnitude;
  if (a >= inf || b >= inf) {
    return ((a > inf && (signaling || !(a & quiet))) || (b > inf && (signaling || !(b & quiet))))
               ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID
               : 0;
  }
  return !flush && ((a && !(a & inf)) || (b && !(b & inf)))
             ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM
             : 0;
}

template <int Bits, int Lanes, typename Call> void check_gfx950_compare(Call call, Call numeric) {
  using Mask = WaveMask<Lanes>;
  auto input = make_compare_float_inputs<Bits, Lanes>();
  for (int half = 0; half < (Bits == 16 ? 2 : 1); ++half) {
    // Lane 0 and Lanes-1: sNaN vs +normal (Lanes-1 checks upper-half Wave64 status);
    // Lane 1: qNaN vs +normal; Lane 2: +subnormal vs +normal;
    // Lane 3: +subnormal vs +Inf (nonfinite suppresses denorm).
    write_compare_operand(input.v, 0, Bits, compare_class_value<Bits>(half ? 1 : 0), half);
    write_compare_operand(input.v, Lanes - 1, Bits, compare_class_value<Bits>(half ? 1 : 0), half);
    write_compare_operand(input.v, 1, Bits, compare_class_value<Bits>(half ? 0 : 1), half);
    write_compare_operand(input.v, 2, Bits, compare_class_value<Bits>(7), half);
    write_compare_operand(input.v, 3, Bits, compare_class_value<Bits>(7), half);
    write_compare_operand(input.v + 2, 0, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v + 2, Lanes - 1, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v + 2, 1, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v + 2, 2, Bits, compare_class_value<Bits>(8), half);
    write_compare_operand(input.v + 2, 3, Bits, compare_class_value<Bits>(9), half);
  }
  const uint64_t accepted =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_A |
      RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (Bits == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B : 0);
  expect_alu_invalid_flags<Bits != 64>(
      [&](uint64_t flags, uint64_t mode) {
        Mask result = ~Mask(0);
        uint32_t status = 0x100;
        int error = call(flags, 0, mode, &result, nullptr, nullptr, &status);
        EXPECT_EQ(result, ~Mask(0));
        EXPECT_EQ(status, 0x100U);
        return error;
      },
      accepted);
  for (uint64_t cpu : supported_cpu_levels()) {
    for (uint64_t semantics : semantics_modes()) {
      for (int scenario = 0; scenario < (Bits == 64 ? 9 : 11); ++scenario) {
        Mask exec_mask = scenario == 2 || scenario == 3      ? Mask(2)
                         : scenario == 4                     ? Mask(1)
                         : scenario == 5                     ? Mask(0)
                         : scenario == 6                     ? Mask(4)
                         : scenario == 7                     ? Mask(8)
                         : scenario == (Bits == 64 ? 8 : 10) ? (Mask(1) << (Lanes - 1))
                                                             : ~Mask(0);
        uint64_t mode = scenario == 3 || scenario == 5 ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0;
        mode |= RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_B;
        if ((scenario == 1 || scenario == 9) && Bits == 16) {
          mode |= RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B;
        }
        if (scenario == 8 && Bits != 64) {
          mode |= dpp_modes[0];
        }
        if (scenario == 9) {
          mode |= dpp_modes[6];
        }
        const bool dx10_clamp_off = scenario != 0;
        const bool flush = (scenario & 1) != 0;
        const uint64_t flags =
            cpu | semantics | (dx10_clamp_off ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0) |
            (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE
                   : 0);
        const uint64_t numeric_flags =
            cpu |
            (semantics == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? RJ_INTERNAL_ARITH_SEMANTICS_LOOSE
             : semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
                 ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT
                 : RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) |
            (flush ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_IEEE_MODE
                   : 0);
        Mask expected = ~Mask(0);
        ASSERT_EQ(numeric(numeric_flags, exec_mask, mode, &expected,
                          input.template operand < Bits == 64 ? 2 : 1 > (0),
                          input.template operand < Bits == 64 ? 2 : 1 > (2), nullptr),
                  RJ_INTERNAL_ARITH_SUCCESS);
        uint32_t expected_status = 0x100;
        const bool reports =
            (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) &&
            dx10_clamp_off;
        if (reports) {
          uint32_t causes = 0;
          (void)comparison_mask<Lanes>(mode, exec_mask, [&](int source, int lane) {
            const uint64_t av =
                compare_operand(input.v, source, Bits, mode & RJ_INTERNAL_ARITH_ALU_HIGH_A);
            const uint64_t bv =
                compare_operand(input.v + 2, lane, Bits, mode & RJ_INTERNAL_ARITH_ALU_HIGH_B);
            causes |= expected_gfx950_pair_causes<Bits>(av, bv, flush,
                                                        (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0);
            return false;
          });
          expected_status |= causes;
        }
        for (int aliasing_register : {-1, 0, 2}) {
          expect_comparison(
              input, expected, RJ_INTERNAL_ARITH_SUCCESS, aliasing_register,
              [&](auto &registers, Mask *result) {
                uint32_t status = 0x100;
                int error = call(
                    flags, exec_mask, mode, result,
                    exec_mask ? registers.template operand < Bits == 64 ? 2 : 1 > (0) : nullptr,
                    exec_mask ? registers.template operand < Bits == 64 ? 2 : 1 > (2) : nullptr,
                    &status);
                EXPECT_EQ(status, expected_status);
                return error;
              });
        }
      }
    }
  }
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_f_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_f_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_f_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_f_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_lt_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_lt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_lt_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_lt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_eq_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_eq_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_eq_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_eq_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_le_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_le_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_le_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_le_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_gt_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_gt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_gt_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_gt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_lg_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_lg_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_lg_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_lg_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_ge_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_ge_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_ge_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_ge_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_o_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_o_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_o_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_o_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_u_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_u_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_u_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_u_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_nge_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_nge_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_nge_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_nge_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_nlg_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_nlg_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_nlg_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_nlg_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_ngt_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_ngt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_ngt_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_ngt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_nle_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_nle_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_nle_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_nle_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_neq_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_neq_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_neq_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_neq_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_nlt_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_nlt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_nlt_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_nlt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmp_t_f16_w32_gfx950,
                               rj_internal_arith_v_cmp_t_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmp_t_f16_w64_gfx950,
                               rj_internal_arith_v_cmp_t_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_f_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_f_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_f_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_f_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_lt_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_lt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_lt_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_lt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_eq_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_eq_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_eq_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_eq_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_le_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_le_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_le_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_le_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_gt_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_gt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_gt_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_gt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_lg_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_lg_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_lg_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_lg_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_ge_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_ge_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_ge_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_ge_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_o_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_o_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_o_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_o_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_u_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_u_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_u_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_u_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_nge_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_nge_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_nge_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_nge_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_nlg_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_nlg_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_ngt_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_ngt_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_nle_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_nle_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_nle_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_nle_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_neq_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_neq_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_neq_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_neq_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_nlt_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_nlt_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF16W32Gfx950, Arithmetic) {
  check_gfx950_compare<16, 32>(rj_internal_arith_v_cmpx_t_f16_w32_gfx950,
                               rj_internal_arith_v_cmpx_t_f16_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF16W64Gfx950, Arithmetic) {
  check_gfx950_compare<16, 64>(rj_internal_arith_v_cmpx_t_f16_w64_gfx950,
                               rj_internal_arith_v_cmpx_t_f16_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_f_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_f_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_f_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_f_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_lt_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_lt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_lt_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_lt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_eq_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_eq_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_eq_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_eq_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_le_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_le_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_le_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_le_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_gt_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_gt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_gt_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_gt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_lg_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_lg_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_lg_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_lg_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_ge_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_ge_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_ge_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_ge_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_o_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_o_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_o_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_o_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_u_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_u_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_u_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_u_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_nge_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_nge_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_nge_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_nge_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_nlg_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_nlg_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_nlg_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_nlg_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_ngt_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_ngt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_ngt_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_ngt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_nle_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_nle_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_nle_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_nle_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_neq_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_neq_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_neq_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_neq_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_nlt_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_nlt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_nlt_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_nlt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmp_t_f32_w32_gfx950,
                               rj_internal_arith_v_cmp_t_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmp_t_f32_w64_gfx950,
                               rj_internal_arith_v_cmp_t_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_f_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_f_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_f_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_f_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_lt_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_lt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_lt_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_lt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_eq_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_eq_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_eq_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_eq_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_le_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_le_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_le_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_le_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_gt_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_gt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_gt_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_gt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_lg_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_lg_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_lg_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_lg_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_ge_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_ge_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_ge_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_ge_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_o_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_o_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_o_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_o_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_u_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_u_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_u_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_u_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_nge_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_nge_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_nge_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_nge_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_nlg_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_nlg_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_ngt_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_ngt_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_nle_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_nle_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_nle_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_nle_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_neq_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_neq_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_neq_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_neq_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_nlt_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_nlt_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF32W32Gfx950, Arithmetic) {
  check_gfx950_compare<32, 32>(rj_internal_arith_v_cmpx_t_f32_w32_gfx950,
                               rj_internal_arith_v_cmpx_t_f32_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF32W64Gfx950, Arithmetic) {
  check_gfx950_compare<32, 64>(rj_internal_arith_v_cmpx_t_f32_w64_gfx950,
                               rj_internal_arith_v_cmpx_t_f32_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_f_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_f_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpFF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_f_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_f_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_lt_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_lt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_lt_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_lt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_eq_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_eq_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpEqF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_eq_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_eq_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_le_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_le_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_le_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_le_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_gt_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_gt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_gt_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_gt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_lg_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_lg_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpLgF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_lg_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_lg_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_ge_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_ge_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpGeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_ge_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_ge_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_o_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_o_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpOF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_o_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_o_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_u_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_u_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpUF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_u_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_u_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_nge_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_nge_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_nge_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_nge_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_nlg_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_nlg_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNlgF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_nlg_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_nlg_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_ngt_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_ngt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNgtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_ngt_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_ngt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_nle_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_nle_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNleF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_nle_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_nle_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_neq_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_neq_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNeqF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_neq_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_neq_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_nlt_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_nlt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpNltF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_nlt_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_nlt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmp_t_f64_w32_gfx950,
                               rj_internal_arith_v_cmp_t_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpTF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmp_t_f64_w64_gfx950,
                               rj_internal_arith_v_cmp_t_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_f_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_f_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxFF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_f_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_f_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_lt_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_lt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_lt_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_lt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_eq_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_eq_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxEqF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_eq_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_eq_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_le_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_le_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_le_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_le_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_gt_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_gt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_gt_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_gt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_lg_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_lg_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxLgF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_lg_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_lg_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_ge_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_ge_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxGeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_ge_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_ge_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_o_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_o_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxOF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_o_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_o_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_u_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_u_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxUF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_u_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_u_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_nge_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_nge_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgeF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_nge_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_nge_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_nlg_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNlgF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_nlg_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlg_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_ngt_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNgtF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_ngt_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_ngt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_nle_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_nle_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNleF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_nle_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_nle_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_neq_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_neq_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNeqF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_neq_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_neq_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_nlt_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxNltF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_nlt_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_nlt_f64_w64);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF64W32Gfx950, Arithmetic) {
  check_gfx950_compare<64, 32>(rj_internal_arith_v_cmpx_t_f64_w32_gfx950,
                               rj_internal_arith_v_cmpx_t_f64_w32);
}

// Check this predicate's binding, numeric mask and gfx950 TRAPSTS causes.
TEST(CompareCmpxTF64W64Gfx950, Arithmetic) {
  check_gfx950_compare<64, 64>(rj_internal_arith_v_cmpx_t_f64_w64_gfx950,
                               rj_internal_arith_v_cmpx_t_f64_w64);
}
} // namespace
