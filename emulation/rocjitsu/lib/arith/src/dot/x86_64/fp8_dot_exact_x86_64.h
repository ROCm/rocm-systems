// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD bit-exact FP8/BF8 DOT4 vector execution and masked result stores.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "dot/x86_64/exact_dot8_x86_64.h"
#include "rj_arith/detail/rj_arith_dot.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot8 {

// DOT4 is one group of the DOT8 model: four byte products share an alignment
// grid before the accumulator joins them. Operand half selection is resolved by
// the entry point, so only the C modifiers remain here.
// All reads for a SIMD block precede its masked store, including aliased C/D.
template <bool Bf8A, bool Bf8B>
void fp8_dot4_exact(uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d, const uint32_t *a,
                    const uint32_t *b, const uint32_t *c) {
  for (int lane = 0; lane < 32; lane += Columns) {
    Vec largest_a = constant<Vec>(0), largest_b = constant<Vec>(0);
    Factor left[4], right[4];
    decode_word4<Bf8A>(load<Vec>(a + lane), left, largest_a);
    decode_word4<Bf8B>(load<Vec>(b + lane), right, largest_b);

    Vec products[4], grids[4];
    RJ_ARITH_UNROLL(4)
    for (int i = 0; i < 4; ++i) {
      products[i] = mul_units(left[i].units, right[i].units);
      grids[i] = add(left[i].grid, right[i].grid);
    }

    Vec acc = load<Vec>(c + lane);
    if (instruction_flags & RJ_ARITH_DOT_ABS_C) {
      acc = bit_and(acc, constant<Vec>(INT32_MAX));
    }
    if (instruction_flags & RJ_ARITH_DOT_NEG_C) {
      acc = bit_xor(acc, constant<Vec>(INT32_MIN));
    }
    const Group groups[1] = {align4(products, grids)};
    Vec result = round_groups(groups, acc);

    // Only columns holding a NaN or infinity factor need the exception order.
    if (special_mask_from_largest16<Bf8A>(largest_a) | special_mask_from_largest16<Bf8B>(largest_b))
        [[unlikely]] {
      Exceptions seen{constant<Vec>(0), constant<Vec>(0), constant<Vec>(0)};
      for (int i = 0; i < 4; ++i) {
        classify(seen, left[i].units, right[i].units);
      }
      result = resolve(seen, acc, result);
    }
    masked_store(d + lane, exec_mask >> lane, result);
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot8
