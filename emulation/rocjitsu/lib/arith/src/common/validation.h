// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared flag validation, semantics resolution, FP bit casts, and CPU level checks.
// Internal helpers shared by instruction implementations; not part of the public C API.

#pragma once

#include "common/bits.h"
#include "common/exec_mask.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>
#include <type_traits>

namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE {

// Guest controls shared by FP16 and FP32 FMA. gfx11 additionally accepts DX10_CLAMP_OFF.
inline constexpr uint64_t kFmaGuestFpFlags = RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                             RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                             RJ_ARITH_FP_IEEE_MODE | RJ_ARITH_FP_ROUND_MASK;

// Supported instruction fields for the FMA families.
inline constexpr uint32_t kFma32InstructionFlags =
    RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_NEG_C | RJ_ARITH_ALU_ABS_A |
    RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_ABS_C | RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP;
inline constexpr uint32_t kFma16InstructionFlags = kFma32InstructionFlags | RJ_ARITH_ALU_HIGH_A |
                                                   RJ_ARITH_ALU_HIGH_B | RJ_ARITH_ALU_HIGH_C |
                                                   RJ_ARITH_ALU_HIGH_D;

// Reinterpret FP32 bits as float without conversion or aliasing violations.
inline float as_float(uint32_t v) { return rocjitsu::arith::bit_cast<float>(v); }

// Return the FP32 bit pattern without numeric conversion.
inline uint32_t as_bits(float f) { return rocjitsu::arith::bit_cast<uint32_t>(f); }

// Reinterpret FP64 bits without numeric conversion.
inline double as_double(uint64_t bits) { return rocjitsu::arith::bit_cast<double>(bits); }

// Return the FP64 representation without numeric conversion.
inline uint64_t double_bits(double value) { return rocjitsu::arith::bit_cast<uint64_t>(value); }

// GFX10 routes that were historically backed by CDNA keep that implementation
// for explicitly requested Loose and BestEffort. Compatibility selects the
// qualified RDNA entry, which resolves status according to its own contract.
inline bool uses_inherited_gfx10_numeric(uint64_t flags) {
  return (flags & RJ_ARITH_SEMANTICS_MASK) <= RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT;
}

// Resolve only the semantics field for validation; explicit modes are unchanged.
// Callers preserve any additional Compatibility policy before calling this helper.
inline uint64_t resolve_compatibility(uint64_t flags, uint64_t semantics) {
  return (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_COMPATIBILITY
             ? (flags & ~RJ_ARITH_SEMANTICS_MASK) | semantics
             : flags;
}

// Test the caller-selected CPU level, ignoring semantics and fine-grained feature bits.
inline bool cpu_level_at_least(uint64_t flags, uint64_t level) {
  return (flags & RJ_CPU_LEVEL_MASK) >= level;
}

// These queries operate on resolved semantics; validation rejects reserved values.
inline bool is_exact(uint64_t flags) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  return semantics >= RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT &&
         semantics <= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
}

// Return whether resolved semantics require guest FP status reporting.
inline bool reports_fp_status(uint64_t flags) {
  return (flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
}

// A composed instruction may calculate its own status around a numeric sub-operation.
inline uint64_t without_fp_status(uint64_t flags) {
  return reports_fp_status(flags)
             ? (flags & ~RJ_ARITH_SEMANTICS_MASK) | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT
             : flags;
}

// Accept ordinary semantics modes 0..3; reject reserved or unresolved compatibility modes.
inline int validate_semantics(uint64_t flags) {
  return (flags & RJ_ARITH_SEMANTICS_MASK) > RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
             ? RJ_ARITH_ERROR_INVALID_FLAGS
             : RJ_ARITH_SUCCESS;
}

// Resolve Compatibility to Loose and reject exact requests for an entry point whose numeric
// model has not been checked against its architecture's hardware. Mode 2 reports the missing
// exactness evidence; so does mode 3 on an entry without a status operand. Mode 3 on an entry
// with a status operand passes through, so the shared entry validates the remaining controls
// and reports the missing status model exactly as its exact-capable sibling does.
inline int loose_only(uint64_t &flags, bool status_operand) {
  flags = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);
  if (int error = validate_semantics(flags)) {
    return error;
  }
  const bool exact_request =
      (flags & RJ_ARITH_SEMANTICS_MASK) >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  if (exact_request && !(status_operand && reports_fp_status(flags))) {
    return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return RJ_ARITH_SUCCESS;
}

// Validate CPU, semantics, instruction bits, and supported guest FP flags. Return an error
// without accessing operands or outputs. Callers mask out supported instruction bits;
// unsupported_instruction_flags must be zero.
inline int validate(uint64_t flags, uint64_t unsupported_instruction_flags,
                    uint64_t supported_fp_flags = 0) {
  // Only advertised guest FP controls are accepted; compatibility must already be resolved by
  // the entry point.
  constexpr uint64_t known = RJ_CPU_LEVEL_MASK | RJ_ARITH_SEMANTICS_MASK | RJ_ARITH_FP16_OVFL;
  if ((flags & ~(known | supported_fp_flags)) || (flags & RJ_CPU_LEVEL_MASK) > RJ_CPU_X86_64_ZEN4 ||
      unsupported_instruction_flags || validate_semantics(flags)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  return RJ_ARITH_SUCCESS;
}

} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
