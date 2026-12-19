// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32/FP64 scaling by powers of two with guest rounding and denormal policies.
// Backend declarations shared by dispatch and SIMD code.

#pragma once

#include "rj_arith/detail/rj_arith_common.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace rocjitsu::arith {

// Return one FP32 scale under validated guest controls. Defined once at baseline
// ISA so exceptional SIMD lanes cannot select a higher-ISA inline definition.
uint32_t ldexp_f32_value_baseline(uint32_t input, int32_t adjustment, uint64_t flags,
                                  uint32_t instruction_flags, bool quiet_snan);

// Return one FP64 scale under validated guest controls. Defined once at baseline
// ISA so exceptional SIMD lanes cannot select a higher-ISA inline definition.
uint64_t ldexp_f64_value_baseline(uint64_t input, int32_t adjustment, uint64_t flags,
                                  uint32_t instruction_flags, bool quiet_snan);

// The LDEXP kernels below take six register arguments so a cold path is
// reachable by a frameless jmp tail call. Two values ride in the unused high
// bits of flags instead of becoming a seventh, stack-passed argument: the NaN
// policy, and the lane an AVX2 cold path resumes from. Callers pack with
// pack_ldexp_flags and kernels read them back through the accessors below.
inline constexpr uint64_t kLdexpQuietSnanFlag = 1ULL << 63;
inline constexpr uint64_t kLdexpStartLaneMask = 63ULL << 56;

// Public flags occupy the low 26 bits, so the packed fields cannot collide
// with a control a caller supplied. A new public flag up here breaks this.
inline constexpr uint64_t kLdexpPublicFlags =
    RJ_INTERNAL_CPU_LEVEL_MASK | RJ_INTERNAL_CPU_FEATURES_MASK | RJ_INTERNAL_ARITH_STRICT |
    RJ_INTERNAL_ARITH_SEMANTICS_MASK | RJ_INTERNAL_ARITH_FP16_OVFL |
    RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
    RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF |
    RJ_INTERNAL_ARITH_FP_ROUND_MASK;
static_assert(((kLdexpQuietSnanFlag | kLdexpStartLaneMask) & kLdexpPublicFlags) == 0,
              "packed LDEXP fields must not overlap any public flag");

// The accessors live in the per-ISA implementation namespace: a definition
// emitted into an ISA-specific object must carry that ISA's identity, which
// the archive audit enforces. common/isa.h's using-directive keeps callers
// writing rocjitsu::arith::pack_ldexp_flags unchanged.
namespace RJ_ARITH_IMPL_NAMESPACE {

inline constexpr uint64_t pack_ldexp_flags(uint64_t flags, bool quiet_snan) {
  return flags | (quiet_snan ? kLdexpQuietSnanFlag : 0);
}

inline constexpr uint64_t pack_ldexp_start_lane(uint64_t flags, int lane) {
  return flags | (uint64_t(lane) << 56);
}

inline constexpr bool ldexp_quiet_snan(uint64_t flags) {
  return (flags & kLdexpQuietSnanFlag) != 0;
}

inline constexpr int ldexp_start_lane(uint64_t flags) {
  return int((flags & kLdexpStartLaneMask) >> 56);
}

// Strip the packed fields, leaving the guest controls the models expect.
inline constexpr uint64_t ldexp_guest_flags(uint64_t flags) {
  return flags & ~(kLdexpQuietSnanFlag | kLdexpStartLaneMask);
}

} // namespace RJ_ARITH_IMPL_NAMESPACE

// Scale FP32 exactly, repairing only boundary/subnormal lanes through the
// baseline model. Preserve aliases and lanes outside exec_mask.
void ldexp_f32_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *d, const uint32_t *a, const uint32_t *b);

// AVX-512 counterpart of the exact FP32 scale operation above.
void ldexp_f32_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *d, const uint32_t *a, const uint32_t *b);

// Scale FP64 exactly in native 32-bit word lanes, repairing only boundary and
// subnormal lanes through the baseline model. Preserve aliases and inactive lanes.
void ldexp_f64_exact_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b);

// AVX-512 counterpart of the exact FP64 scale operation above.
void ldexp_f64_exact_x86_64_v4(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b);

// Scale FP64 with nearest rounding and guest denormal/output controls. Normal scales and
// nonfinite inputs use exponent-only SIMD; unusual ranges remain vectorized too.
void ldexp_f64_loose_x86_64_v3(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                               uint32_t *const *d, const uint32_t *const *a, const uint32_t *b);

// Scale FP32/FP64 by powers of two. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void ldexp_x86_64_v4(bool fp64, uint32_t exec_mask, uint32_t instruction_flags, uint32_t *const *d,
                     const uint32_t *const *a, const uint32_t *b);

// Scale FP32/FP64 by powers of two. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void ldexp_guest_x86_64_v4(bool fp64, uint64_t flags, uint32_t exec_mask,
                           uint32_t instruction_flags, uint32_t *const *d, const uint32_t *const *a,
                           const uint32_t *b);

} // namespace rocjitsu::arith
