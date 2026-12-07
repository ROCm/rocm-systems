// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compile scalar FMA and division repairs once with the library's baseline CPU settings.

#include "fp/scalar_repair.h"
#include "fp/div_scale_impl.h"
#include "fp/fma_exceptions.h"
#include "fp/fma_scalar.h"
#include "fp/half_fma_scalar.h"
#include "fp/mixed_fma_scalar.h"
#include "fp/mul_exceptions.h"

namespace rocjitsu::arith {

// Apply the scalar FP32 instruction model to an exceptional SIMD lane.
[[gnu::noinline]] uint32_t repair_fma_f32_status(uint32_t a, uint32_t b, uint32_t c, uint64_t flags,
                                                 uint32_t modifiers) {
  return fma_exceptions_f32(a, b, c, flags, modifiers);
}

[[gnu::noinline]] uint32_t repair_fma_f32(uint32_t a, uint32_t b, uint32_t c, uint64_t flags,
                                          uint32_t instruction_flags, bool rdna3, bool dx9_zero) {
  return fma_instruction_value(a, b, c, flags, instruction_flags, rdna3, dx9_zero);
}

uint32_t repair_binary_f32(Binary op, uint32_t a, uint32_t b, uint64_t flags, uint32_t mode,
                           bool rdna3, uint32_t &causes) {
  uint32_t x = alu_input_bits(a, mode), y = alu_input_bits(b, mode >> 1);
  if (op == Binary::Mul) {
    causes |= mul_exceptions_f32(a, b, flags, mode);
    return fma_instruction_value(x, y, (x ^ y) & 0x80000000, flags, 0, rdna3, false);
  }
  if (op == Binary::Subrev) {
    x ^= 0x80000000;
    causes |= add_exceptions_f32<Binary::Subrev>(a, b, flags, mode);
  } else if (op == Binary::Sub) {
    y ^= 0x80000000;
    causes |= add_exceptions_f32<Binary::Sub>(a, b, flags, mode);
  } else {
    causes |= add_exceptions_f32<Binary::Add>(a, b, flags, mode);
  }
  return fma_instruction_value(x, 0x3f800000, y, flags, 0, rdna3, false);
}

// Apply the scalar FP16 model after the SIMD caller selects operand halves.
[[gnu::noinline]] uint16_t repair_fma_f16(uint16_t a, uint16_t b, uint16_t c, uint64_t flags,
                                          uint32_t instruction_flags, bool rdna3,
                                          uint32_t *status) {
  return rdna3 ? half_fma_value<true>(a, b, c, instruction_flags, flags, status)
               : half_fma_value<false>(a, b, c, instruction_flags, flags, status);
}

// Apply the inherited mixed-FMA model to one exceptional SIMD lane.
[[gnu::noinline]] uint32_t repair_mixed_fma(MixedFma destination, bool rdna3, uint64_t flags,
                                            uint32_t instruction_flags, uint32_t a, uint32_t b,
                                            uint32_t c, uint32_t d) {
  uint32_t operands[] = {a, b, c};
  for (int i = 0; i < 3; ++i) {
    operands[i] = mixed_fma_input(operands[i], instruction_flags >> i,
                                  mixed_fma_flush_input(flags, instruction_flags >> i));
  }
  if (destination == MixedFma::Float) {
    uint32_t value = fma_value_f32(operands[0], operands[1], operands[2], flags, rdna3);
    return instruction_flags & RJ_ARITH_ALU_CLAMP ? fma_clamp_f32(value, flags) : value;
  }
  int shift = destination == MixedFma::High ? 16 : 0;
  auto half = mixed_fma_half_value(operands[0], operands[1], operands[2],
                                   instruction_flags & RJ_ARITH_ALU_CLAMP, flags);
  return (d & ~(0xffffU << shift)) | (uint32_t(half) << shift);
}

// Resolve exceptional decoded mixed operands without emitting scalar model code in SIMD objects.
[[gnu::noinline]] uint16_t repair_mixed_special(uint32_t a, uint32_t b, uint32_t c) {
  return mixed_fma_special(a, b, c);
}

// Apply the scalar DIV_SCALE model to a lane whose scaled value leaves the normal range.
[[gnu::noinline]] uint32_t repair_div_scale_f32(uint32_t a, uint32_t b, uint32_t c,
                                                uint32_t instruction_flags, bool quiet_nan,
                                                uint64_t flags) {
  return division_scale<32>(a, b, c, instruction_flags, quiet_nan, flags).value;
}

// Apply the scalar DIV_SCALE model to a lane whose scaled value leaves the normal range.
[[gnu::noinline]] uint64_t repair_div_scale_f64(uint64_t a, uint64_t b, uint64_t c,
                                                uint32_t instruction_flags, bool quiet_nan,
                                                uint64_t flags) {
  return division_scale<64>(a, b, c, instruction_flags, quiet_nan, flags).value;
}

} // namespace rocjitsu::arith
