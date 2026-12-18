// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared FP64 unary checks and unsupported-semantics expectations.

#pragma once

#include "common/cpu.h"
#include "common/registers.h"
#include "common/semantics.h"
#include "fp/elementwise.h"
#include "fp/omod_f64_test.h"
#include "fp/reference.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith::test {

// Exercise the common FP64 unary contract, including exact modes rejected on
// RDNA3, modifiers, EXEC, aliasing, and untouched FP status. The caller
// supplies the entry point and an independent scalar reference expression. RDNA
// OMOD checks for models whose scaling stages are tested separately.
template <int Lanes, typename Call, typename Reference>
void check_loose_unary_f64(Call call, Reference reference, bool gfx12, bool check_omod = true,
                           bool accepts_exact = true, bool reports_integral = false,
                           bool frexp = false, bool reports_fract = false,
                           double positive_normal_best_effort_rtol = 1e-14) {
  static_assert(Lanes == 32 || Lanes == 64);
  using Mask = std::conditional_t<Lanes == 32, uint32_t, uint64_t>;
  using Registers = rocjitsu::arith::test::Registers<10, Lanes>;
  Registers input = make_fp_inputs<64, Lanes>();
  Registers witness;
  write_fp(witness.v, 0, 64,
           0x3ff8000000000000ULL); // A positive, nonintegral finite input.
  if (check_omod) {
    check_fp64_omod<Lanes>(
        [&](uint64_t flags, uint64_t modifier, uint32_t *const *d) {
          return call(flags, Mask(1), modifier, d, witness.v, nullptr);
        },
        reference(1.5), gfx12);
  }

  auto invalid_request = [&](uint64_t flags, uint64_t mode) {
    Registers r = input;
    int aliasing_offset = 6;
    Mask exec_mask = ~Mask(0);
    uint32_t fp_status = 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0;

    int result = call(flags, exec_mask, mode, r.v + aliasing_offset, r.v, &fp_status);
    r.expect_preserved(input, 0, 0);
    EXPECT_EQ(fp_status, 0x80000000U | RJ_INTERNAL_ARITH_EXCEPTION_FLOAT_DIV0);
    EXPECT_EQ(call(flags, exec_mask, mode, nullptr, nullptr, &fp_status), result);
    return result;
  };
  expect_invalid_fp_requests(invalid_request);

  // Both architectures accept strict numeric semantics; only FP status is
  // unsupported. The reference is computed independently; unsupported modes are
  // checked as error contracts.
  const auto cpu_levels = rocjitsu::arith::test::supported_cpu_levels();
  for (uint64_t cpu : cpu_levels) {
    for (uint64_t semantics : rocjitsu::arith::test::semantics_modes()) {
      for (uint64_t mode : {uint64_t(0), uint64_t(RJ_INTERNAL_ARITH_ALU_NEG_A),
                            uint64_t(RJ_INTERNAL_ARITH_ALU_CLAMP)}) {
        for (Mask exec_mask :
             {Mask(0), ~Mask(0), Mask(0xaaaaaaaaaaaaaaaaULL), Mask(1) << (Lanes - 1)}) {
          for (int aliasing_offset : {6, 0, 2, 1}) {
            SCOPED_TRACE(::testing::Message() << cpu << '/' << semantics << '/' << mode << '/'
                                              << exec_mask << '/' << aliasing_offset);
            Registers r = input, expected_registers = input;
            uint64_t flags = cpu | semantics;
            uint32_t fp_status = 0x80000000U;

            int result = call(flags, exec_mask, mode, r.v + aliasing_offset, r.v, &fp_status);
            if (!reports_integral && !frexp && !reports_fract &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
              EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS);
              r.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            if (!accepts_exact && semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
              EXPECT_EQ(result, RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS);
              r.expect_preserved(input, 0, 0);
              EXPECT_EQ(fp_status, 0x80000000U);
              continue;
            }
            ASSERT_EQ(result, RJ_INTERNAL_ARITH_SUCCESS);
            uint32_t expected_status = 0x80000000U;
            uint64_t relaxed_lanes = 0;
            for (int lane = 0; lane < Lanes; ++lane) {
              if (!((exec_mask >> lane) & 1)) {
                continue;
              }
              if ((reports_integral || frexp) && gfx12 && !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
                  semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
                const uint64_t mag = read_fp(input.v, lane, 64) & 0x7fffffffffffffffULL;
                if ((frexp && mag == 0x7ff0000000000000ULL) ||
                    (mag > 0x7ff0000000000000ULL && !(mag & (1ULL << 51)))) {
                  expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INVALID;
                }
                if (mag && mag < (1ULL << 52)) {
                  expected_status |= RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM;
                }
              }
              const double input_value = fp_value(read_fp(input.v, lane, 64), 64);
              double x = modified_fp(input_value, mode, 0);
              double value = reference(x);
              const bool modifiers_are_noops =
                  !(mode & RJ_INTERNAL_ARITH_ALU_CLAMP) || (value > 0 && value <= 1);
              if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT &&
                  modifiers_are_noops && x > 0 && std::isnormal(x)) {
                relaxed_lanes |= uint64_t{1} << lane;
              }
              if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
                value = !(value > 0) ? 0 : std::min(value, 1.0);
              }
              write_fp(expected_registers.v + aliasing_offset, lane, 64, fp_bits(value, 64));
            }

            if (reports_fract &&
                semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {
              EXPECT_EQ(fp_status & ~0x7fU, 0x80000000U);
            } else {
              EXPECT_EQ(fp_status, expected_status);
            }
            expect_fp_result<64>(input, r, expected_registers, exec_mask, aliasing_offset, mode,
                                 RJ_INTERNAL_ARITH_SEMANTICS_LOOSE,
                                 /*atol=*/1e-14, /*rtol=*/1e-14, relaxed_lanes,
                                 positive_normal_best_effort_rtol);
          }
        }
      }
    }
  }
}

} // namespace rocjitsu::arith::test
