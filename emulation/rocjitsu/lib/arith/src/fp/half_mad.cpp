// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Legacy half MAD uses a rounded FP32 intermediate before FP16 narrowing.

#include "fp/half_mad.h"
#include "common/alu.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "fp/float_output.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Validate the loose-only model before reading inputs or changing outputs.
int validate_mad(uint64_t &flags, uint64_t mode) {
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~uint64_t(rocjitsu::arith::kFma16InstructionFlags),
          rocjitsu::arith::kFmaGuestFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >= RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Select and modify a raw half without changing its NaN payload or quiet bit.
uint16_t input_half(uint32_t word, uint32_t mode) {
  uint16_t bits = uint16_t(word >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0));
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    bits &= 0x7fff;
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
    bits ^= 0x8000;
  }
  return bits;
}

// Evaluate active lanes, preserving the unselected destination half and allowing register aliases.
void mad(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d, const uint32_t *a,
         const uint32_t *b, const uint32_t *c) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::half_mad_x86_64_v4(flags, exec_mask, mode, d, a, b, c);
    return;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::half_mad_x86_64_v3(flags, exec_mask, mode, d, a, b, c);
    return;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    float x = rocjitsu::arith::f16_to_float(input_half(a[lane], mode));
    float y = rocjitsu::arith::f16_to_float(input_half(b[lane], mode >> 1));
    float z = rocjitsu::arith::f16_to_float(input_half(c[lane], mode >> 2));
    // Half products fit exactly in FP32. Keep the subsequent FP32 rounding:
    // fused rounding directly to half would change inherited MAD results.
    float value = x * y + z;
    uint16_t half = rocjitsu::arith::float_to_f16(value, flags & RJ_INTERNAL_ARITH_FP16_OVFL);
    result[lane] = rocjitsu::arith::selection_output<16>(half, mode, flags);
  }
  const int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[lane] = (d[lane] & ~(0xffffU << shift)) | (result[lane] << shift);
    }
  }
}

// Dispatch both wave widths after one validation, before any partial-wave writes.
template <typename Mask>
int run(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d, const uint32_t *const *a,
        const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = validate_mad(flags, mode)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  mode = rocjitsu::arith::rdna3_output_modifiers(flags, mode);
  for (int offset = 0; offset < int(sizeof(Mask) * 8); offset += 32) {
    mad(flags, uint32_t(exec_mask >> offset), uint32_t(mode), d[0] + offset, a[0] + offset,
        b[0] + offset, c[0] + offset);
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// MI350X (gfx950) half MAD/MAC: two separately rounded FP16 steps with mandatory
// input/output subnormal flushing at both steps, IEEE-gated sNaN preservation, and
// gated OMOD/CLAMP on the final step.
void separately_rounded_mad_gfx950(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                                   const uint32_t *a, const uint32_t *b, const uint32_t *c) {
  alignas(64) uint32_t x[32], y[32], z[32], product[32] = {}, result[32] = {};
  for (int lane = 0; lane < 32; ++lane) {
    x[lane] = input_half(a[lane], mode);
    y[lane] = input_half(b[lane], mode >> 1);
    z[lane] = input_half(c[lane], mode >> 2);
  }
  const uint64_t arithmetic =
      (flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT |
      RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  const uint64_t add_modifiers =
      mode & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP);
  const uint32_t *px = x, *py = y, *pz = z, *pp = product;
  uint32_t *pd = product, *pr = result;
  rj_internal_arith_v_mul_f16_w32_gfx950(arithmetic, ~0U, 0, &pd, &px, &py, nullptr);
  rj_internal_arith_v_add_f16_w32_gfx950(arithmetic, ~0U, add_modifiers, &pr, &pp, &pz, nullptr);
  const int shift = mode & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 16 : 0;
  for (uint32_t active = exec_mask; active; active &= active - 1) {
    int lane = __builtin_ctz(active);
    d[lane] = (d[lane] & ~(0xffffU << shift)) | ((result[lane] & 0xffffU) << shift);
  }
}

template <typename Mask>
int run_gfx950(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
               const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if (int error = rocjitsu::arith::validate(
          flags, mode & ~uint64_t(rocjitsu::arith::kFma16InstructionFlags),
          rocjitsu::arith::kFmaGuestFpFlags | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) {
    return error;
  }
  // MI350X half MAD/MAC never modifies TRAPSTS across all guest MODE states (Wave 3A).
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  // FP16 output flushing is mandatory here, so OMOD is gated by IEEE alone, not by FP16 DENORM.
  mode = rocjitsu::arith::rdna3_output_modifiers(
      flags | RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS, mode);
  const bool exact = rocjitsu::arith::is_exact(flags) || (flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK);
  for (int offset = 0; offset < int(sizeof(Mask) * 8); offset += 32) {
    const auto evaluate = exact ? separately_rounded_mad_gfx950 : mad;
    evaluate(flags, uint32_t(exec_mask >> offset), uint32_t(mode), d[0] + offset, a[0] + offset,
             b[0] + offset, c[0] + offset);
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Evaluate half MAD; errors leave both destination storage and FP status unchanged.
int rj_internal_arith_v_mad_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate half MAD; errors leave both destination storage and FP status unchanged.
int rj_internal_arith_v_mad_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, const uint32_t *const *c,
                                    [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate half MAD; errors leave both destination storage and FP status unchanged.
int rj_internal_arith_v_mad_legacy_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate half MAD; errors leave both destination storage and FP status unchanged.
int rj_internal_arith_v_mad_legacy_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx90a MAD; unsupported semantics leave all outputs unchanged.
int rj_internal_arith_v_mad_f16_w32_gfx90a(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx90a MAD; unsupported semantics leave all outputs unchanged.
int rj_internal_arith_v_mad_f16_w64_gfx90a(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx90a MAD; unsupported semantics leave all outputs unchanged.
int rj_internal_arith_v_mad_legacy_f16_w32_gfx90a(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate gfx90a MAD; unsupported semantics leave all outputs unchanged.
int rj_internal_arith_v_mad_legacy_f16_w64_gfx90a(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return run(flags, exec_mask, instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_mad_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run_gfx950(flags, exec_mask, instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_mad_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *trapsts) {
  return run_gfx950(flags, exec_mask, instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_mad_legacy_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return run_gfx950(flags, exec_mask, instruction_flags, d, a, b, c);
}

int rj_internal_arith_v_mad_legacy_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const uint32_t *const *a,
                                                  const uint32_t *const *b,
                                                  const uint32_t *const *c,
                                                  [[maybe_unused]] uint32_t *trapsts) {
  return run_gfx950(flags, exec_mask, instruction_flags, d, a, b, c);
}
