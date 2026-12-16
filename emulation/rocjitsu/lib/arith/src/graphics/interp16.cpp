// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP16 interpolation with packed source selection and staged rounding.
// Owns public entry points and their validation/dispatch policy.

#include "common/float_encoding.h"
#include "common/validation.h"
#include "fp/fp64_impl.h"
#include "fp/half_fma_scalar.h"
#include "fp/mixed_fma_scalar.h"
#include "graphics/interp.h"
#include "graphics/interp16_scalar.h"
#include "graphics/interp_guest.h"
#include "rj_arith/detail/rj_arith_graphics.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace rocjitsu::arith {
// Preserve discarded bits without using host floating-point arithmetic.
static double interp16_round_odd(uint32_t a, uint32_t b, uint32_t c) {
  return as_double(fma_finite_round_odd(a, b, c));
}

// Evaluate the interpolation stage with round-to-zero FP32 intermediate arithmetic.
float interp16_rtz_float(uint32_t a, uint32_t b, uint32_t c) {
  if ((a & 0x7fffffff) >= 0x7f800000 || (b & 0x7fffffff) >= 0x7f800000 ||
      (c & 0x7fffffff) >= 0x7f800000) {
    return __builtin_fmaf(as_float(a), as_float(b), as_float(c));
  }
  uint64_t bits = fma_finite_round_odd(a, b, c);
  uint32_t sign = uint32_t(bits >> 32) & 0x80000000;
  int exponent = int((bits >> 52) & 2047) - 1023;
  uint64_t significand = (bits & 0xfffffffffffffULL) | (1ULL << 52);
  if (exponent > 127) {
    return as_float(sign | 0x7f7fffff);
  }
  if (exponent < -149) {
    return as_float(sign);
  }
  if (exponent < -126) {
    return as_float(sign | uint32_t(significand >> (-exponent - 97)));
  }
  return as_float(sign | (uint32_t(exponent + 127) << 23) |
                  (uint32_t(significand >> 29) & 0x7fffff));
}

// Evaluate the interpolation stage with round-to-zero FP16 output.
static uint16_t interp16_rtz_half(uint32_t a, uint32_t b, uint32_t c, bool clamp) {
  uint16_t result;
  if ((a & 0x7fffffff) >= 0x7f800000 || (b & 0x7fffffff) >= 0x7f800000 ||
      (c & 0x7fffffff) >= 0x7f800000) {
    result = mixed_fma_special(a, b, c);
  } else {
    uint64_t bits = double_bits(interp16_round_odd(a, b, c));
    unsigned exponent = unsigned((bits >> 52) & 2047);
    uint16_t sign = uint16_t((bits >> 48) & 0x8000);
    uint64_t significand = (bits & 0xfffffffffffffULL) | (1ULL << 52);
    if (exponent < 999) {
      result = sign;
    } else if (exponent > 1038) {
      result = sign | 0x7bff;
    } else if (exponent < 1009) {
      result = sign | uint16_t(significand >> (1051 - exponent));
    } else {
      result = sign | uint16_t(((exponent - 1009) << 10) + (significand >> 42));
    }
  }
  return clamp ? half_fma_clamp(result) : result;
}
} // namespace rocjitsu::arith

namespace {
// Evaluate an FP16 interpolation stage for the selected lanes. Reject invalid controls before
// changing outputs.
template <bool P2, bool Rtz>
int run(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *const *d,
        const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_NEG_C | RJ_INTERNAL_ARITH_ALU_CLAMP |
                         RJ_INTERNAL_ARITH_ALU_HIGH_A |
                         (P2 ? RJ_INTERNAL_ARITH_ALU_HIGH_D : RJ_INTERNAL_ARITH_ALU_HIGH_C);
  if (int error =
          rocjitsu::arith::validate(flags, mode & ~known, rocjitsu::arith::interp_fp_flags)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const auto guest = [&](uint32_t lanes) {
    return lanes ? rocjitsu::arith::interp_guest<P2, true, Rtz>(flags, lanes, mode, d, a, b, c)
                 : RJ_INTERNAL_ARITH_SUCCESS;
  };
  // Exact requests repair nonfinite blocks through the inherited model. Loose keeps
  // native arithmetic, including NaNs, and narrows only the final half result.
  if (flags & rocjitsu::arith::interp_round_denorm_flags) {
    return guest(exec_mask);
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (!rocjitsu::arith::is_exact(flags) &&
      rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::interp16_loose_x86_64_v4<P2, Rtz>(flags, exec_mask, mode, d[0], a[0], b[0],
                                                       c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    return guest(rocjitsu::arith::interp16_x86_64_v3<P2, Rtz>(flags, exec_mask, mode, d[0], a[0],
                                                              b[0], c[0]));
  }
#endif
  unsigned sa = mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0,
           sc = mode & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 16 : 0,
           sd = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    // Interpolation coefficients come from fixed lanes of each quad; B and the P2 accumulator
    // remain per-lane.
    unsigned quad = lane & ~3u;
    uint32_t x = rocjitsu::arith::as_bits(
                 rocjitsu::arith::f16_to_float(uint16_t(a[0][quad + (P2 ? 2 : 1)] >> sa))),
             y = b[0][lane];
    uint32_t z =
        P2 ? c[0][lane]
           : rocjitsu::arith::as_bits(rocjitsu::arith::f16_to_float(uint16_t(c[0][quad] >> sc)));
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      x ^= 0x80000000;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
      y ^= 0x80000000;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_C) {
      z ^= 0x80000000;
    }
    if (rocjitsu::arith::is_exact(flags) && ((exec_mask >> lane) & 1u) &&
        ((x & 0x7fffffff) >= 0x7f800000 || (y & 0x7fffffff) >= 0x7f800000 ||
         (z & 0x7fffffff) >= 0x7f800000)) {
      return guest(exec_mask);
    }
    if constexpr (P2) {
      uint16_t h;
      if (!rocjitsu::arith::is_exact(flags)) {
        float value = __builtin_fmaf(rocjitsu::arith::as_float(x), rocjitsu::arith::as_float(y),
                                     rocjitsu::arith::as_float(z));
        // Finite FP32 overflow still saturates when narrowed with RTZ or FP16_OVFL.
        if ((Rtz || (flags & RJ_INTERNAL_ARITH_FP16_OVFL)) && __builtin_isinf(value) &&
            (x & 0x7fffffffU) < 0x7f800000U && (y & 0x7fffffffU) < 0x7f800000U &&
            (z & 0x7fffffffU) < 0x7f800000U) {
          value = rocjitsu::arith::as_float((rocjitsu::arith::as_bits(value) & 0x80000000U) |
                                            0x7f7fffffU);
        }
        if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
            !((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) && __builtin_isnan(value))) {
          value = !(value > 0) ? 0 : value > 1 ? 1 : value;
        }
        h = Rtz && __builtin_isfinite(value)
                ? rocjitsu::arith::half_fma_narrow(rocjitsu::arith::double_bits(double(value)),
                                                   flags & RJ_INTERNAL_ARITH_FP16_OVFL, 3)
                : rocjitsu::arith::float_to_f16(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL);
      } else {
        h = Rtz ? rocjitsu::arith::interp16_rtz_half(x, y, z, mode & RJ_INTERNAL_ARITH_ALU_CLAMP)
                : rocjitsu::arith::mixed_fma_half_value(x, y, z, mode & RJ_INTERNAL_ARITH_ALU_CLAMP,
                                                        flags & RJ_INTERNAL_ARITH_FP16_OVFL);
      }
      result[lane] = (d[0][lane] & ~(65535u << sd)) | (uint32_t(h) << sd);
    } else {
      float value = Rtz && rocjitsu::arith::is_exact(flags)
                        ? rocjitsu::arith::interp16_rtz_float(x, y, z)
                        : __builtin_fmaf(rocjitsu::arith::as_float(x), rocjitsu::arith::as_float(y),
                                         rocjitsu::arith::as_float(z));
      if ((mode & RJ_INTERNAL_ARITH_ALU_CLAMP) &&
          !((flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) && __builtin_isnan(value))) {
        value = !(value > 0) ? 0 : value > 1 ? 1 : value;
      }
      result[lane] = rocjitsu::arith::as_bits(value);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate an FP16 interpolation stage for Wave64. Reject invalid controls before changing
// outputs.
template <bool P2, bool Rtz>
int run_wave64(uint64_t flags, uint64_t exec_mask, uint32_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = run<P2, Rtz>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }

  // Quad broadcasts never cross a 32-lane half.
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *av = a[0] + half * 32, *bv = b[0] + half * 32, *cv = c[0] + half * 32;
    if (int error =
            run<P2, Rtz>(flags, uint32_t(exec_mask >> (half * 32)), mode, &dest, &av, &bv, &cv)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Execute INTERP_P10_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p10_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<false, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P2_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p2_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<true, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P10_RTZ_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p10_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P2_RTZ_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p2_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P10_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p10_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<false, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P2_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p2_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<true, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P10_RTZ_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p10_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Execute INTERP_P2_RTZ_F16_F32 for the selected lanes.
// Return errors before changing outputs. Inactive destination lanes are preserved.
int rj_internal_arith_v_interp_p2_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (instruction_flags >> 32) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return run_wave64<true, true>(flags, exec_mask, instruction_flags, d, a, b, c);
}
