// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Inherited FP32 binary exception policies, separate from strict-mode qualification.
// MUL shares the hardware classifier with explicit reporting.
// Uses the default host FP environment without changing its controls.

#pragma once

#include "common/alu.h"
#include "common/validation.h"
#include "fp/binary.h"
#include "fp/fma_exceptions.h"
#include "fp/mul_exceptions.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Classify one unmodified gfx12 source before guest input flushing.
inline uint32_t binary_input_causes_f32(uint32_t bits, uint64_t flags) {
  const uint32_t magnitude = bits & 0x7fffffff;
  if (magnitude > 0x7f800000 && !(magnitude & 0x400000)) {
    return RJ_ARITH_EXCEPTION_INVALID;
  }
  return !(flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS) && magnitude && magnitude < 0x800000
             ? RJ_ARITH_EXCEPTION_INPUT_DENORM
             : 0;
}

// Retain shared/alu_exceptions.h's native-nearest MUL classifier for RDNA3 and gfx1250.
// These entry points retain their inherited Compatibility policy. Its cause
// classifier observes raw inputs independently of the numeric guest controls.
inline uint32_t compatibility_mul_causes(uint32_t a, uint32_t b, uint32_t omod, bool gfx12) {
  const uint32_t ma = a & 0x7fffffff, mb = b & 0x7fffffff;
  const float x = as_float(a), y = as_float(b);
  const float scale = omod == 1 ? 2.0f : omod == 2 ? 4.0f : omod == 3 ? 0.5f : 1.0f;
  const double exact = double(x) * double(y) * scale;
  const float result = (x * y) * scale;
  const uint32_t magnitude = as_bits(result) & 0x7fffffff;
  uint32_t causes =
      ((ma && ma < 0x800000) || (mb && mb < 0x800000)) ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
  if (ma < 0x7f800000 && mb < 0x7f800000 && magnitude == 0x7f800000) {
    causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
  }
  if (!(gfx12 && omod)) {
    if (exact != 0 && magnitude < 0x800000) {
      causes |= RJ_ARITH_EXCEPTION_UNDERFLOW;
    }
    if (__builtin_isfinite(exact) && double(result) != exact) {
      causes |= RJ_ARITH_EXCEPTION_INEXACT;
    }
  }
  return causes;
}

// Inspect participating source lanes before any possibly aliased destination writes.
// On RDNA4 MUL uses the hardware classifier shared with explicit reporting
// (fp/mul_exceptions.h): range causes follow participating EXEC lanes, while DPP row/bank
// controls that suppress a destination also suppress that lane's INVALID, as in the inherited
// model. RDNA3 and gfx1250 keep the inherited classifier until captures establish the flags.
template <Binary Op, bool Rdna3, bool Gfx1250 = false>
inline uint32_t compatibility_binary_causes(uint64_t flags, uint32_t exec_mask, uint32_t write_mask,
                                            uint32_t modifiers, const uint32_t *a,
                                            const uint32_t *b) {
  uint32_t causes = 0;
  for (int lane = 0; lane < 32; ++lane) {
    if (!(exec_mask & (1U << lane))) {
      continue;
    }
    if constexpr (Op == Binary::Mul && (Rdna3 || Gfx1250)) {
      const uint32_t x = alu_input_bits(a[lane], modifiers);
      const uint32_t y = alu_input_bits(b[lane], modifiers >> 1);
      causes |= compatibility_mul_causes(x, y, (modifiers >> 6) & 3, Gfx1250);
    } else if constexpr (Op == Binary::Mul) {
      uint32_t lane_causes = mul_exceptions_f32(a[lane], b[lane], flags, modifiers);
      if (!(write_mask & (1U << lane))) {
        lane_causes &= ~RJ_ARITH_EXCEPTION_INVALID;
      }
      causes |= lane_causes;
    } else if constexpr (Op == Binary::Add || Op == Binary::Sub || Op == Binary::Subrev) {
      if constexpr (!Rdna3 && !Gfx1250) {
        if (write_mask & (1U << lane)) {
          causes |= add_exceptions_f32<Op>(a[lane], b[lane], flags, modifiers);
        }
      }
    } else if constexpr (!Rdna3 && !Gfx1250) {
      if (write_mask & (1U << lane)) {
        causes |= binary_input_causes_f32(a[lane], flags) | binary_input_causes_f32(b[lane], flags);
      }
    }
  }
  return causes;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
