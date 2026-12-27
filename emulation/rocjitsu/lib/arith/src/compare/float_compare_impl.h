// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// ISA-local float compare predicate helpers.
#pragma once

#include "common/input_status.h"
#include "common/isa.h"
#include "compare/float_compare.h"
#include "compare/predicate.h"
#include "rj_arith/detail/rj_arith_common.h"
#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// GFX1201 comparisons: nonfinite operands suppress denormal reporting for the pair.
// Signaling NaNs raise invalid; CLAMP makes quiet NaNs signal too. Input flushing suppresses
// input-denormal reporting. Sign modifiers do not affect this classification.
template <int Bits>
uint32_t float_compare_exceptions(uint64_t a, uint64_t b, bool flush, bool signaling = false) {
  return pair_causes(classify_input<Bits>(a), classify_input<Bits>(b), 1, flush, signaling);
}

// Combine less/equal/ordered masks into the requested floating-point predicate mask.
template <unsigned Predicate, typename Mask>
Mask float_compare_result(Mask less, Mask equal, Mask ordered) {
  if constexpr (Predicate == CompareFalse || Predicate == CompareTrue) {
    return Predicate == CompareTrue ? ~Mask(0) : Mask(0);
  }
  // Predicates 8..15 complement the corresponding ordered predicate; NaNs then satisfy
  // unordered forms.
  constexpr unsigned base = Predicate >= CompareUnordered ? CompareTrue - Predicate : Predicate;
  Mask holds;
  if constexpr (base == CompareOrdered) {
    holds = ordered;
  } else {
    holds = integer_compare_result<base>(less, equal) & ordered;
  }
  if constexpr (Predicate >= CompareUnordered) {
    return ~holds;
  }
  return holds;
}

// Preserve scalar SCC callers' integer bit-0 semantics when inputs are Boolean.
template <unsigned Predicate> uint32_t float_compare_result(bool less, bool equal, bool ordered) {
  return float_compare_result<Predicate, uint32_t>(less, equal, ordered);
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
