// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/isa.h"
#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// The bit width selects one lane array or a tuple of independently stored VGPRs.
template <unsigned Bits, typename Word>
using VgprOperand = std::conditional_t<(Bits <= 32), Word *, Word *const *>;
template <unsigned Bits> using VgprSource = VgprOperand<Bits, const uint32_t>;

// Select the register containing a word of a fixed-width operand.
inline const uint32_t *vgpr_word(const uint32_t *single, unsigned) { return single; }
inline const uint32_t *vgpr_word(const uint32_t *const *tuple, unsigned word) {
  return tuple[word];
}

// Present staged register pointers to a width-specific instruction, including empty EXEC probes.
template <unsigned Words, typename T> inline auto vgpr_operand(T *const *registers) {
  if constexpr (Words == 1) {
    return registers ? registers[0] : nullptr;
  } else {
    return registers;
  }
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
