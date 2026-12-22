// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// x86 SIMD bit-exact packed FP16/BF16 DOT2 vector execution and masked result stores.
// Shared vector helpers; entry-point policy and dispatch remain in the family callers.

#pragma once

#include "dot/x86_64/exact_dot_x86_64.h"
#include "rj_arith/detail/rj_arith_common.h"

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot {

// Packed DOT2 runs the same integer model as the FP32 form. It differs only at
// the edges: the accumulator arrives as one 16-bit half and widens exactly, and
// the packed result replaces one half of D.
// All reads for a SIMD block precede its masked store, including aliased C/D.
template <bool Bf16, bool Gfx11, typename V>
void half_dot_exact(bool saturate, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *d,
                    const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  constexpr int Width = sizeof(V) / sizeof(uint32_t);
  const int c_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0;
  const int d_shift = instruction_flags & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  const auto keep = constant<V>(d_shift ? 0xffff : ~0xffff);

  // Each operand carries one ABS/NEG pair: A at bits 0 and 3, B and C one and
  // two bits above, which is why the callers pass shifted controls.
  const auto select = [](V words, int shift, uint32_t controls) {
    auto bits = bit_and(shift_right(words, shift), constant<V>(0xffff));
    if (controls & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      bits = bit_and(bits, constant<V>(0x7fff));
    }
    if (controls & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      bits = bit_xor(bits, constant<V>(0x8000));
    }
    return bits;
  };

  for (int lane = 0; lane < 32; lane += Width) {
    auto av = load<V>(a + lane), bv = load<V>(b + lane);
    V left[2] = {select(av, 0, instruction_flags), select(av, 16, instruction_flags)};
    V right[2] = {select(bv, 0, instruction_flags >> 1), select(bv, 16, instruction_flags >> 1)};

    // Widening the packed accumulator is exact in both formats, so the model
    // below is the FP32 one with a packed output grid.
    auto acc = widen<Bf16>(select(load<V>(c + lane), c_shift, instruction_flags >> 2));
    auto result = shift_left(dot<Bf16, Gfx11, true>(left, right, acc, saturate), d_shift);
    result = bit_or(result, bit_and(load<V>(d + lane), keep));
    masked_store(d + lane, exec_mask >> lane, result);
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::exact_dot
