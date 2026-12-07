// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16/FP32 narrowing to FP8/BF8 with nearest or seeded stochastic rounding.
// Owns public entry points and their validation/dispatch policy.

#include "common/float_encoding.h"
#include "common/validation.h"
#include "conversion/fp8_narrow_impl.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

using rocjitsu::arith::Fp8NarrowPolicy;

// Classify one gfx12 FP32->FP8/BF8 lane (sNaN -> INVALID, unflushed denormal -> INPUT_DENORM).
template <bool Stochastic>
inline uint32_t fp8_narrow_causes_f32(uint32_t a, uint32_t b, uint64_t flags) {
  const bool flush = flags & RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
  auto element = [flush](uint32_t v) -> uint32_t {
    const uint32_t mag = v & 0x7fffffffU;
    if (mag > 0x7f800000U) {
      return !(mag & 0x400000U) ? RJ_ARITH_EXCEPTION_INVALID : 0;
    }
    return !flush && mag && mag < 0x800000U ? RJ_ARITH_EXCEPTION_INPUT_DENORM : 0;
  };
  if constexpr (Stochastic) {
    (void)b;
    return element(a);
  } else {
    const uint32_t causes = element(a) | element(b);
    return causes & RJ_ARITH_EXCEPTION_INVALID ? RJ_ARITH_EXCEPTION_INVALID : causes;
  }
}

// Narrow FP16/FP32 to FP8/BF8 for the selected lanes. Reject invalid controls before changing
// outputs.
template <bool Bf8, bool Stochastic, bool Half = false, bool Gfx12PackedFp8 = false,
          bool ReportStatus = false>
int convert(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
            const uint32_t *const *a, const uint32_t *const *b,
            Fp8NarrowPolicy policy = Fp8NarrowPolicy::Gfx12, uint32_t *excp_flag_user = nullptr) {
  if (ReportStatus && exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t exec_mask, const uint32_t *const *source) {
          return convert<Bf8, Stochastic, Half, Gfx12PackedFp8, ReportStatus>(
              flags, exec_mask, uint32_t(mode), d, source, b, policy, excp_flag_user);
        });
  }
  if constexpr (Half && Stochastic) {
    // Legacy F16 stochastic conversion consumes the selected raw half.
    mode &= ~(RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A);
  }
  if constexpr (Half && !Stochastic) {
    // Both packed halves are SRC0, so its modifiers apply to each half.
    mode = (mode & ~(RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_NEG_B)) |
           ((mode & RJ_ARITH_ALU_ABS_A) ? RJ_ARITH_ALU_ABS_B : 0) |
           ((mode & RJ_ARITH_ALU_NEG_A) ? RJ_ARITH_ALU_NEG_B : 0);
  }
  const uint32_t known =
      RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A |
      (Stochastic ? RJ_ARITH_CVT_BYTE_3
                  : RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_NEG_B | RJ_ARITH_ALU_HIGH_D) |
      (Half ? RJ_ARITH_ALU_HIGH_A : 0);
  const uint64_t supported_fp_flags = policy == Fp8NarrowPolicy::Gfx950
                                          ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS
                                      : ReportStatus ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS
                                                     : 0;
  if (int error = rocjitsu::arith::validate(flags, mode & ~known, supported_fp_flags)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  const bool report = ReportStatus && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  if constexpr (ReportStatus && !Half) {
    if (report) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |= fp8_narrow_causes_f32<Stochastic>(a[0][lane], b ? b[0][lane] : 0, flags);
        }
      }
    }
  }
  bool saturate = !Half && (flags & RJ_ARITH_FP16_OVFL);
  bool flush_out =
      policy == Fp8NarrowPolicy::Gfx950 && (flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS);
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V4)) {
    rocjitsu::arith::fp8_narrow_x86_64_v4<Bf8, Stochastic, Half, Gfx12PackedFp8>(
        exec_mask, mode, saturate, d[0], a[0], b ? b[0] : nullptr, policy, flush_out);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_CPU_X86_64_V3)) {
    rocjitsu::arith::fp8_narrow_x86_64_v3<Bf8, Stochastic, Half>(
        exec_mask, mode, saturate, d[0], a[0], b ? b[0] : nullptr, policy, flush_out);
    if (report) {
      *excp_flag_user |= causes;
    }
    return RJ_ARITH_SUCCESS;
  }
#endif
  unsigned shift = Stochastic ? ((mode >> 16) & 3) * 8 : mode & RJ_ARITH_ALU_HIGH_D ? 16 : 0;
  uint32_t selected = (Stochastic ? 255u : 65535u) << shift;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t av = a[0][lane], bv = b ? b[0][lane] : 0;
    if constexpr (Half) {
      if constexpr (!Stochastic) {
        bv = rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(uint16_t(av >> 16)));
      }
      int shift = Stochastic && (mode & RJ_ARITH_ALU_HIGH_A) ? 16 : 0;
      av = rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(uint16_t(av >> shift)));
    }
    av &= mode & RJ_ARITH_ALU_ABS_A ? 0x7fffffff : UINT32_MAX;
    av ^= mode & RJ_ARITH_ALU_NEG_A ? 0x80000000 : 0;
    uint32_t value =
        rocjitsu::arith::narrow_fp8<Bf8, Stochastic>(av, bv, saturate, policy, flush_out);
    if constexpr (!Stochastic) {
      bv &= mode & RJ_ARITH_ALU_ABS_B ? 0x7fffffff : UINT32_MAX;
      bv ^= mode & RJ_ARITH_ALU_NEG_B ? 0x80000000 : 0;
      value |= rocjitsu::arith::narrow_fp8<Bf8, false>(bv, 0, saturate, policy, flush_out) << 8;
    }
    result[lane] = (d[0][lane] & ~selected) | (value << shift);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_ARITH_SUCCESS;
}

// Narrow FP16/FP32 to FP8/BF8 for Wave64. Reject invalid controls before changing outputs.
template <bool Bf8, bool Stochastic, bool Half = false, bool Gfx12PackedFp8 = false,
          bool ReportStatus = false>
int convert_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                   const uint32_t *const *a, const uint32_t *const *b,
                   Fp8NarrowPolicy policy = Fp8NarrowPolicy::Gfx12,
                   uint32_t *excp_flag_user = nullptr) {
  if (ReportStatus && exec_mask && !excp_flag_user && rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_ARITH_ERROR_INVALID_FLAGS;
  }
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = convert<Bf8, Stochastic, Half, Gfx12PackedFp8, ReportStatus>(
          flags, 0, mode, nullptr, nullptr, nullptr, policy, excp_flag_user)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_ARITH_SUCCESS;
  }
  const bool report = ReportStatus && rocjitsu::arith::reports_fp_status(flags);
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags = rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *source_a = a[0] + half * 32, *source_b = b ? b[0] + half * 32 : nullptr;
    if (int error = convert<Bf8, Stochastic, Half, Gfx12PackedFp8, ReportStatus>(
            flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, &dest, &source_a,
            b ? &source_b : nullptr, policy, report ? &causes : nullptr)) {
      return error;
    }
  }
  if (report) {
    *excp_flag_user |= causes;
  }
  return RJ_ARITH_SUCCESS;
}

// Keep floating-source modifiers; output scaling is ignored. The legacy E5M3
// path converts raw sources, and stochastic B is an integer seed.
template <bool Stochastic> uint64_t cdna_narrow_mode(uint64_t mode, Fp8NarrowPolicy policy) {
  uint64_t ignored = RJ_ARITH_ALU_CLAMP | RJ_ARITH_ALU_OMOD_MASK;
  if (Stochastic || policy == Fp8NarrowPolicy::E5M3) {
    ignored |= RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_NEG_B;
  }
  if (policy == Fp8NarrowPolicy::E5M3) {
    ignored |= RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A;
  }
  return mode & ~ignored;
}

} // namespace

// Convert F32 to FP8 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_arith_v_cvt_pk_fp8_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<false, false, false, true, true>(flags, exec_mask, mode, d, a, b,
                                                  Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to BF8 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_bf8_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<true, false, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                  Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to FP8 with seeded stochastic rounding for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_sr_fp8_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<false, true, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                  Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to BF8 with seeded stochastic rounding for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_sr_bf8_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<true, true, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                 Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to FP8 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_fp8_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<false, false, false, true, true>(flags, exec_mask, mode, d, a, b,
                                                         Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to BF8 and pack results with packed elements for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_pk_bf8_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<true, false, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                         Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to FP8 with seeded stochastic rounding for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_sr_fp8_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<false, true, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                         Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Convert F32 to BF8 with seeded stochastic rounding for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_arith_v_cvt_sr_bf8_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b, uint32_t *excp_flag_user) {
  flags = rocjitsu::arith::resolve_compatibility(
      flags, excp_flag_user ? RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS
                            : RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<true, true, false, false, true>(flags, exec_mask, mode, d, a, b,
                                                        Fp8NarrowPolicy::Gfx12, excp_flag_user);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_pk_fp8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b,
                               policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_pk_fp8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert_wave64<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                      b, policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_sr_fp8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                              policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_sr_fp8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert_wave64<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a,
                                     b, policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_pk_bf8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert<true, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b,
                              policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_pk_bf8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert_wave64<true, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                     b, policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_sr_bf8_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert<true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                             policy);
}

// Narrow with inherited gfx942 format, overflow and destination-half rules; honor EXEC.
int rj_arith_v_cvt_sr_bf8_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Fnuz;
  return convert_wave64<true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                                    policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_pk_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b,
                               policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_pk_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert_wave64<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                      b, policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_sr_fp8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                              policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_sr_fp8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert_wave64<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a,
                                     b, policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_pk_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert<true, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b,
                              policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_pk_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert_wave64<true, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                     b, policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_sr_bf8_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert<true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                             policy);
}

// Narrow with MI350X (gfx950) format, overflow, denormal-flush and destination-half rules; honor
// EXEC.
int rj_arith_v_cvt_sr_bf8_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint32_t *const *d, const uint32_t *const *a,
                                         const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Gfx950;
  return convert_wave64<true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                                    policy);
}

// Narrow with inherited gfx1250 format and overflow rules; preserve unselected bytes and lanes.
int rj_arith_v_cvt_pk_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Gfx12;
  if (policy == Fp8NarrowPolicy::Gfx12) {
    return convert<false, false, false, true>(
        flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b, policy);
  }
  return convert<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b,
                               policy);
}

// Narrow with inherited gfx1250 format and overflow rules; preserve unselected bytes and lanes.
int rj_arith_v_cvt_pk_fp8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Gfx12;
  if (policy == Fp8NarrowPolicy::Gfx12) {
    return convert_wave64<false, false, false, true>(
        flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a, b, policy);
  }
  return convert_wave64<false, false>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                      b, policy);
}

// Narrow with inherited gfx1250 format and overflow rules; preserve unselected bytes and lanes.
int rj_arith_v_cvt_sr_fp8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Gfx12;
  return convert<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                              policy);
}

// Narrow with inherited gfx1250 format and overflow rules; preserve unselected bytes and lanes.
int rj_arith_v_cvt_sr_fp8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Gfx12;
  return convert_wave64<false, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a,
                                     b, policy);
}

// Narrow OCP BF8, preserving destination bits outside the selected byte or half.
int rj_arith_v_cvt_pk_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<true, false>(flags, exec_mask,
                              cdna_narrow_mode<false>(mode, Fp8NarrowPolicy::Gfx12), d, a, b,
                              Fp8NarrowPolicy::Gfx12);
}

// Narrow OCP BF8, preserving destination bits outside the selected byte or half.
int rj_arith_v_cvt_pk_bf8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<true, false>(flags, exec_mask,
                                     cdna_narrow_mode<false>(mode, Fp8NarrowPolicy::Gfx12), d, a, b,
                                     Fp8NarrowPolicy::Gfx12);
}

// Narrow OCP BF8, preserving destination bits outside the selected byte or half.
int rj_arith_v_cvt_sr_bf8_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert<true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, Fp8NarrowPolicy::Gfx12),
                             d, a, b, Fp8NarrowPolicy::Gfx12);
}

// Narrow OCP BF8, preserving destination bits outside the selected byte or half.
int rj_arith_v_cvt_sr_bf8_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                          uint32_t *const *d, const uint32_t *const *a,
                                          const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  return convert_wave64<true, true>(flags, exec_mask,
                                    cdna_narrow_mode<true>(mode, Fp8NarrowPolicy::Gfx12), d, a, b,
                                    Fp8NarrowPolicy::Gfx12);
}

// Narrow both FP16 halves of A; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_pk_fp8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Ocp;
  return convert<false, false, true>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                     nullptr, policy);
}

// Narrow both FP16 halves of A; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_pk_fp8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Ocp;
  return convert_wave64<false, false, true>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy),
                                            d, a, nullptr, policy);
}

// Narrow the selected FP16 half using seed B; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_sr_fp8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Ocp;
  return convert<false, true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                                    policy);
}

// Narrow the selected FP16 half using seed B; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_sr_fp8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = mode & RJ_ARITH_ALU_CLAMP ? Fp8NarrowPolicy::E5M3 : Fp8NarrowPolicy::Ocp;
  return convert_wave64<false, true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy),
                                           d, a, b, policy);
}

// Narrow both FP16 halves of A; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_pk_bf8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Ocp;
  return convert<true, false, true>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy), d, a,
                                    nullptr, policy);
}

// Narrow both FP16 halves of A; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_pk_bf8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Ocp;
  return convert_wave64<true, false, true>(flags, exec_mask, cdna_narrow_mode<false>(mode, policy),
                                           d, a, nullptr, policy);
}

// Narrow the selected FP16 half using seed B; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_sr_bf8_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Ocp;
  return convert<true, true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d, a, b,
                                   policy);
}

// Narrow the selected FP16 half using seed B; preserve unselected destination bits and lanes.
int rj_arith_v_cvt_sr_bf8_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                  uint32_t *const *d, const uint32_t *const *a,
                                  const uint32_t *const *b) {
  flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  auto policy = Fp8NarrowPolicy::Ocp;
  return convert_wave64<true, true, true>(flags, exec_mask, cdna_narrow_mode<true>(mode, policy), d,
                                          a, b, policy);
}
