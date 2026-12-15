// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx1250 mixed BF16 FMA: inherited rounding model, validation and dispatch.
// Finite BF16 results retain an exact FP64 product and the addition residual.

#include "fp/mixed_bf16.h"
#include "common/float_encoding.h"
#include "common/validation.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"
#include <stdint.h>

namespace {
// Decode one mixed source without flushing denormals, then apply ABS/NEG.
uint32_t input(uint32_t raw, uint32_t mode) {
  if (mode & RJ_INTERNAL_ARITH_MIX_BF16_A) {
    raw = (raw >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) << 16;
  }
  if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
    raw &= 0x7fffffffU;
  }
  return raw ^ (mode & RJ_INTERNAL_ARITH_ALU_NEG_A ? 0x80000000U : 0);
}

// Evaluate a mixed FMA, then optionally narrow the FP32 result to BF16.
uint32_t mixed_bf16_value(rocjitsu::arith::MixedFma destination, bool clamp, uint32_t a, uint32_t b,
                          uint32_t c) {
  using namespace rocjitsu::arith;
  const float x = as_float(a), y = as_float(b), z = as_float(c);

  float value = __builtin_fmaf(x, y, z);
  if (clamp) {
    value = !(value > 0) ? 0 : value > 1 ? 1 : value;
  }
  if (destination == MixedFma::Float) {
    return as_bits(value);
  }
  // Preserve discarded NaN payload information in the narrowed result.
  const uint32_t bits = as_bits(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return (bits >> 16) | ((bits & 0xffffU) != 0);
  }
  return float_to_bf16(value);
}

// Invoke one mixed FMA, rejecting invalid controls or strict modes before writes.
int run(rocjitsu::arith::MixedFma destination, uint64_t flags, uint32_t exec_mask, uint64_t mode,
        uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
        const uint32_t *const *c) {

  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B | RJ_INTERNAL_ARITH_ALU_NEG_C |
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_ABS_C |
      RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
      RJ_INTERNAL_ARITH_ALU_HIGH_C | RJ_INTERNAL_ARITH_MIX_BF16_A | RJ_INTERNAL_ARITH_MIX_BF16_B |
      RJ_INTERNAL_ARITH_MIX_BF16_C;
  if (int error = rocjitsu::arith::validate(flags, uint32_t(mode) & ~known,
                                            rocjitsu::arith::kFmaGuestFpFlags)) {
    return error;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }
  if (mode >> 32) {
    return rocjitsu::arith::execute_dpp(
        flags, exec_mask, mode, a, [&](uint32_t active, const uint32_t *const *source) {
          return run(destination, flags, active, uint32_t(mode), d, source, b, c);
        });
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    rocjitsu::arith::mixed_bf16_x86_64_v4(destination, exec_mask, uint32_t(mode), d[0], a[0], b[0],
                                          c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::mixed_bf16_x86_64_v3(destination, exec_mask, uint32_t(mode), d[0], a[0], b[0],
                                          c[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    result[lane] =
        mixed_bf16_value(destination, mode & RJ_INTERNAL_ARITH_ALU_CLAMP, input(a[0][lane], mode),
                         input(b[0][lane], mode >> 1), input(c[0][lane], mode >> 2));
    if (destination != rocjitsu::arith::MixedFma::Float) {
      const int shift = destination == rocjitsu::arith::MixedFma::High ? 16 : 0;
      result[lane] = (d[0][lane] & ~(0xffffU << shift)) | (result[lane] << shift);
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Compute mixed FMA into FP32, preserving inactive lanes and returning errors before writes.
int rj_internal_arith_v_fma_mix_f32_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c,
                                             [[maybe_unused]] uint32_t *excp_flag_user) {
  return run(rocjitsu::arith::MixedFma::Float, flags, exec_mask, instruction_flags, d, a, b, c);
}

// Compute mixed FMA into the low BF16 half, preserving inactive lanes and returning errors before
// writes.
int rj_internal_arith_v_fma_mixlo_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  return run(rocjitsu::arith::MixedFma::Low, flags, exec_mask, instruction_flags, d, a, b, c);
}

// Compute mixed FMA into the high BF16 half, preserving inactive lanes and returning errors before
// writes.
int rj_internal_arith_v_fma_mixhi_bf16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           const uint32_t *const *c,
                                           [[maybe_unused]] uint32_t *excp_flag_user) {
  return run(rocjitsu::arith::MixedFma::High, flags, exec_mask, instruction_flags, d, a, b, c);
}
