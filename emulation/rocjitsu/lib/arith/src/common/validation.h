// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared flag validation, semantics queries, FP bit casts, and CPU level checks.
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
inline constexpr uint64_t kFmaGuestFpFlags =
    RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
    RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK;

// Supported instruction fields for the FMA families.
inline constexpr uint32_t kFma32InstructionFlags =
    RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
    RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
    RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP;
inline constexpr uint32_t kFma16InstructionFlags =
    kFma32InstructionFlags | RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
    RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_ALU_HIGH_D;

// Reinterpret FP32 bits as float without conversion or aliasing violations.
inline float as_float(uint32_t v) { return rocjitsu::arith::bit_cast<float>(v); }

// Return the FP32 bit pattern without numeric conversion.
inline uint32_t as_bits(float f) { return rocjitsu::arith::bit_cast<uint32_t>(f); }

// Reinterpret FP64 bits without numeric conversion.
inline double as_double(uint64_t bits) { return rocjitsu::arith::bit_cast<double>(bits); }

// Return the FP64 representation without numeric conversion.
inline uint64_t double_bits(double value) { return rocjitsu::arith::bit_cast<uint64_t>(value); }

// GFX10 routes that were historically backed by CDNA keep that implementation
// only for Loose; every bit-exact mode selects the qualified RDNA entry.
inline bool uses_inherited_gfx10_numeric(uint64_t flags) {
  return (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
}

// Test the caller-selected CPU level, ignoring semantics and fine-grained feature bits.
inline bool cpu_level_at_least(uint64_t flags, uint64_t level) {
  return (flags & RJ_INTERNAL_CPU_LEVEL_MASK) >= level;
}

// Select numerical paths independently of the caller's fallback policy.
inline bool is_exact(uint64_t flags) {
  return (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) != RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
}

// Return whether the requested semantics require guest FP status reporting.
inline bool reports_fp_status(uint64_t flags) {
  return (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
         RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS;
}

// Active reporting calls require a place to publish the instruction's sticky causes.
inline bool missing_fp_status(uint64_t flags, uint64_t exec, const uint32_t *status) {
  return reports_fp_status(flags) && exec && !status;
}

// A composed instruction may calculate its own status around a numeric sub-operation.
inline uint64_t without_fp_status(uint64_t flags) {
  return reports_fp_status(flags) ? (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) |
                                        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN
                                  : flags;
}

// Limit a local copy of the flags to this instruction's available guarantee.
// Call before using the flags to select a kernel or publish status.
inline int limit_semantics(uint64_t &flags, uint64_t supported) {
  const uint64_t requested = flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK;
  if (requested <= supported) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (flags & RJ_INTERNAL_ARITH_STRICT) {
    return requested == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS &&
                   supported >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN
               ? RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS
               : RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  flags = (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | supported;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// An inherited model may already honor guest rounding or NaN priority without
// being qualified on this GPU. A permissive request can use that more accurate
// numerical kernel. Only Loose is guaranteed, and status is never forwarded.
inline int inherited_numeric(uint64_t &flags) {
  if (flags & RJ_INTERNAL_ARITH_STRICT) {
    return limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
  }
  return limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT);
}

// A value-only implementation can lack both requested guarantees. Diagnose its
// missing status first, then enforce its numerical limit on the resolved request.
inline int limit_numeric_only(uint64_t &flags, uint64_t maximum) {
  if (int error = limit_semantics(flags, RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN)) {
    return error;
  }
  return limit_semantics(flags, maximum);
}

// Several architecture wrappers inherit only numerical kernels. Leave strict status
// requests to the instruction's status validator, including its malformed-control checks.
inline int limit_value_only(uint64_t &flags, uint64_t supported) {
  if ((flags & RJ_INTERNAL_ARITH_STRICT) && reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  return limit_semantics(flags, supported);
}

// Validate CPU, semantics, instruction bits, and supported guest FP flags. Return an error
// without accessing operands or outputs. Callers mask out supported instruction bits;
// unsupported_instruction_flags must be zero.
inline int validate(uint64_t flags, uint64_t unsupported_instruction_flags,
                    uint64_t supported_fp_flags = 0) {
  constexpr uint64_t known = RJ_INTERNAL_CPU_LEVEL_MASK | RJ_INTERNAL_ARITH_STRICT |
                             RJ_INTERNAL_ARITH_SEMANTICS_MASK | RJ_INTERNAL_ARITH_FP16_OVFL;
  if ((flags & ~(known | supported_fp_flags)) ||
      (flags & RJ_INTERNAL_CPU_LEVEL_MASK) > RJ_INTERNAL_CPU_X86_64_ZEN4 ||
      unsupported_instruction_flags) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace rocjitsu::arith::RJ_ARITH_IMPL_NAMESPACE
