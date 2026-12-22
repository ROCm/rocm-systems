// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 operand modifiers, output scaling/clamping, and guest denormal rules.
// Also owns the precision-independent pre-GFX12 OMOD gate.
// Internal helpers shared by instruction implementations; not part of the public C API.

#pragma once

#include "common/bits.h"
#include "common/validation.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <stdint.h>

namespace rocjitsu::arith {
enum class FpArch : uint8_t { PreGfx12, Gfx12 };
} // namespace rocjitsu::arith

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// This pre-GFX12 rule disables OMOD under IEEE mode or when output denormals are preserved.
inline uint64_t effective_output_modifiers(uint64_t flags, uint64_t encoded_modifiers) {
  return !(flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) ||
                 (flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE)
             ? encoded_modifiers & ~uint64_t(RJ_INTERNAL_ARITH_ALU_OMOD_MASK)
             : encoded_modifiers;
}

// Existing callers migrate as their instruction family adopts the encoded/effective split.
inline uint64_t rdna3_output_modifiers(uint64_t flags, uint64_t instruction_flags) {
  return effective_output_modifiers(flags, instruction_flags);
}

// Apply ABS then NEG and guest input flushing to FP32 bits. Modifiers are
// shifted to operand A's bit positions; flushing preserves the resulting sign.
inline uint32_t alu_input_bits(uint32_t bits, uint32_t modifiers, uint64_t flags = 0) {
  if (modifiers & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    bits &= 0x7fffffff;
  }
  if (modifiers & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    bits ^= 0x80000000;
  }
  if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && !(bits & 0x7f800000)) {
    bits &= 0x80000000;
  }
  return bits;
}

// Replace FP32 subnormals with zero of the same sign.
inline float flush_denorm_f32(float value) {
  return as_float(alu_input_bits(as_bits(value), 0, RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS));
}

// Apply ABS then NEG to raw FP32 bits and return the operand value.
inline float alu_input(uint32_t bits, uint32_t modifiers) {
  return as_float(alu_input_bits(bits, modifiers));
}

// Clamp raw FP32 to [0, 1], optionally preserving NaNs under DX10_CLAMP_OFF.
inline uint32_t clamp_f32_bits(uint32_t bits, bool preserve_nan) {
  const bool nan = (bits & 0x7fffffff) > 0x7f800000;
  if (nan && preserve_nan) {
    return bits;
  }
  return (bits & 0x80000000) || nan ? 0 : bits > 0x3f800000 ? 0x3f800000 : bits;
}

// Apply OMOD scaling only; the caller handles CLAMP separately.
inline float scale_omod(float value, uint32_t modifiers) {
  switch ((modifiers >> 6) & 3) {
  case 1:
    value *= 2;
    break;
  case 2:
    value *= 4;
    break;
  case 3:
    value *= 0.5f;
    break;
  }
  return value;
}

// Apply host OMOD scaling followed by CLAMP, mapping NaNs to zero when clamping.
// The caller must handle architectural OMOD tininess first; use alu_output_f32
// for FP32 results that still require architectural scaling.
inline float alu_output(float value, uint32_t modifiers) {
  value = scale_omod(value, modifiers);
  return modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP ? as_float(clamp_f32_bits(as_bits(value), false))
                                                 : value;
}

// Scales an FP16 arithmetic result and applies CLAMP. OMOD flushes an
// unscaled tiny result to positive zero; halving a normal into the subnormal
// range produces signed zero instead. The input is represented in FP32.
// AfterRounding compares an exact wider value as if first rounded to nearest
// even at FP16 precision, matching OMOD's scaling of the rounded result: values
// within half a unit below 2^-14 or 2^-13 round up to it. For values already on
// the FP16 grid both forms agree.
template <bool AfterRounding = false> inline float alu_output_f16(float value, uint32_t modifiers) {
  if (modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) {
    constexpr uint32_t smallest_normal = AfterRounding ? 0x387ff000u : 0x38800000u;
    constexpr uint32_t twice_smallest_normal = AfterRounding ? 0x38fff000u : 0x39000000u;
    uint32_t bits = as_bits(value), magnitude = bits & 0x7fffffffu;
    if (magnitude < smallest_normal) {
      value = 0;
    } else if ((modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_HALF) == RJ_INTERNAL_ARITH_ALU_OMOD_HALF &&
               magnitude < twice_smallest_normal) {
      value = as_float(bits & 0x80000000u);
    }
  }
  return alu_output(value, modifiers);
}

// Scale a rounded FP32 result with architectural tiny-result flushing and
// directed overflow. Integer exponent adjustment is independent of host controls.
inline uint32_t scale_omod_f32_bits(uint32_t bits, unsigned omod, unsigned rounding) {
  const uint32_t magnitude = bits & 0x7fffffff;
  if (!omod || magnitude >= 0x7f800000) {
    return bits;
  }
  const unsigned exponent = magnitude >> 23;
  if (!exponent) {
    return 0;
  }
  if (omod == 3) {
    return exponent == 1 ? bits & 0x80000000 : bits - 0x800000;
  }
  if (exponent + omod >= 255) {
    const bool infinity = rounding == 0 || rounding == (bits >> 31 ? 2u : 1u);
    return (bits & 0x80000000) | (infinity ? 0x7f800000 : 0x7f7fffff);
  }
  return bits + (omod << 23);
}

// Scale an already rounded FP32 result. Tiny unscaled
// results become +0; halving a normal result below twice minimum normal gives
// signed zero, independently of guest denormal mode.
inline float scale_omod_f32(float value, uint32_t modifiers) {
  unsigned omod = (modifiers >> 6) & 3;
  if (omod) {
    uint32_t raw = as_bits(value), magnitude = raw & 0x7fffffff;
    if (magnitude < 0x00800000) {
      value = 0.0f;
    } else if (omod == 3 && magnitude < 0x01000000) {
      value = as_float(raw & 0x80000000);
    }
  }
  return scale_omod(value, modifiers);
}

// Apply FP32 OMOD flushing, then CLAMP. Callers preserve NaNs by clearing CLAMP.
inline float alu_output_f32(float value, uint32_t modifiers) {
  value = scale_omod_f32(value, modifiers);
  return modifiers & RJ_INTERNAL_ARITH_ALU_CLAMP ? as_float(clamp_f32_bits(as_bits(value), false))
                                                 : value;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
