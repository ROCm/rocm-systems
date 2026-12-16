// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Guest sine/cosine exception classification, separate from numeric evaluation.
// Internal helpers shared by instruction implementations; not part of the public C API.

#pragma once

#include "common/bits.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::trig {

// Return SIN/COS exception bits for preserved denormals and nearest-even.
// Input and result are IEEE encodings, before output modifiers. Signs do not
// affect flags. RX 9070 treats subnormal FP32 COS inputs as an exact zero input;
// FP16 COS still reports input-denormal/inexact for its subnormal inputs.
template <int Width>
inline uint32_t exceptions(uint32_t input, uint32_t result, bool cosine, uint32_t mode) {
  constexpr unsigned fraction = Width == 16 ? 10 : 23, bias = Width == 16 ? 15 : 127;
  constexpr uint32_t sign = 1U << (Width - 1), infinity = (2 * bias + 1) << fraction;
  input &= sign - 1;
  if (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) {
    return 0;
  }
  if (input >= infinity) {
    return input == infinity || !(input & (1U << (fraction - 1)))
               ? RJ_INTERNAL_ARITH_EXCEPTION_INVALID
               : 0;
  }
  if (!input || (Width == 32 && cosine && input < (1U << fraction))) {
    return 0;
  }
  uint32_t flags = input < (1U << fraction) ? RJ_INTERNAL_ARITH_EXCEPTION_INPUT_DENORM : 0;
  if (mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK) {
    return flags;
  }

  // Multiples of a quarter turn produce exact 0 or +/-1. Every other finite
  // input reports inexact, even if the rounded approximation is 0 or +/-1.
  int shift = int(fraction + bias - 2) - int(input >> fraction);
  if (shift <= 0 || (shift <= int(fraction) && !(input & ((1U << shift) - 1)))) {
    return flags;
  }
  flags |= RJ_INTERNAL_ARITH_EXCEPTION_INEXACT;
  if (!cosine && (result & (sign - 1)) < (1U << fraction)) {
    flags |= RJ_INTERNAL_ARITH_EXCEPTION_UNDERFLOW;
  }
  return flags;
}

// Flushed subnormal angles follow the status of zero. An unmodified result
// and the published result classify identically when OMOD or CLAMP is encoded.
template <int Width, bool Cosine>
inline uint32_t input_causes(uint64_t flags, uint32_t mode, uint32_t input, uint32_t result) {
  constexpr uint32_t magnitude_mask = Width == 16 ? 0x7fffU : 0x7fffffffU;
  constexpr uint32_t min_normal = Width == 16 ? 0x400U : 0x800000U;
  if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) &&
      (input & magnitude_mask) < min_normal) {
    return 0;
  }
  return exceptions<Width>(input, result, Cosine, mode);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE::trig
