// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Floating-point class tests producing one predicate bit per lane.
// Owns public entry points and their validation/dispatch policy.

// Class bits follow rocjitsu's execute_v_cmp_class_f{16,32,64} bitwise models.

#include "compare/class.h"
#include "common/validation.h"
#include "compare/sdwa_operand.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_compare.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
// Test floating-point classes for the selected lanes. Reject invalid controls before changing
// outputs.
template <int Bits>
int classify_wave32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                    const uint32_t *const *a, const uint32_t *const *b) {
  if (mode >> 32) {
    if constexpr (Bits == 64) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    if (!(mode & (RJ_INTERNAL_ARITH_DPP8 | RJ_INTERNAL_ARITH_DPP16)) ||
        !rocjitsu::arith::valid_dpp(mode)) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
  }
  const uint32_t known =
      RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_CLAMP |
      (Bits == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B : 0);
  if (int error = rocjitsu::arith::validate(flags, uint32_t(mode) & ~known,
                                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    return error;
  }
  if (!exec_mask) {
    *d = 0;
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if constexpr (Bits != 64) {
    if (mode >> 32) {
      uint32_t permuted[32];
      const uint32_t *source = permuted;
      if (mode & RJ_INTERNAL_ARITH_DPP8) {
        rocjitsu::arith::dpp8_source(flags, exec_mask, mode, permuted, a[0]);
      } else {
        exec_mask = rocjitsu::arith::dpp16_source(flags, exec_mask, mode, permuted, a[0]);
      }
      return classify_wave32<Bits>(flags, exec_mask, uint32_t(mode), d, &source, b);
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    *d = rocjitsu::arith::class_x86_64_v4<Bits>(mode, a, b[0]) & exec_mask;
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    *d = rocjitsu::arith::class_x86_64_v3<Bits>(mode, a, b[0]) & exec_mask;
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  // Classification uses encoded bits, so sNaNs are identified without FP evaluation.
  constexpr unsigned fraction_bits = Bits == 16 ? 10 : Bits == 32 ? 23 : 20;
  constexpr uint32_t exponent_mask = Bits == 16 ? 31 : Bits == 32 ? 255 : 2047;
  constexpr uint32_t sign = Bits == 16 ? 0x8000 : 0x80000000;
  uint32_t result = 0;

  // Clang lowers vectorized variable shifts to FP conversions on baseline x86,
  // raising exception flags even with FENV_ACCESS enabled. Keep this path scalar.
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t high = a[Bits == 64 ? 1 : 0][lane], classes = b[0][lane];
    if constexpr (Bits == 16) {
      high = (high >> (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 16 : 0)) & 65535;
      classes >>= mode & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 16 : 0;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      high &= ~sign;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      high ^= sign;
    }
    uint32_t exponent = (high >> fraction_bits) & exponent_mask;
    uint32_t fraction = high & ((1u << fraction_bits) - 1);
    if constexpr (Bits == 64) {
      fraction |= a[0][lane];
    }
    int index;
    if (exponent == exponent_mask && fraction) {
      index = (high >> (fraction_bits - 1)) & 1;
    } else {
      index = exponent == exponent_mask ? 9 : exponent ? 8 : fraction ? 7 : 6;
      if (high & sign) {
        index = 11 - index;
      }
    }
    result |= ((classes >> index) & 1) << lane;
  }
  *d = result & exec_mask;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Test floating-point classes for Wave64. Reject invalid controls before changing outputs.
template <int Bits>
int classify_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint64_t *d,
                    const uint32_t *const *a, const uint32_t *const *b) {
  uint32_t masks[2] = {};

  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error = classify_wave32<Bits>(flags, 0, mode, masks, nullptr, nullptr)) {
    return error;
  }
  if (exec_mask) {
    for (int half = 0; half < 2; ++half) {
      uint64_t half_instruction_flags = mode;
      if (mode & RJ_INTERNAL_ARITH_DPP16) {
        uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
        half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                                 (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
      }
      constexpr int words = Bits == 64 ? 2 : 1;
      const uint32_t *source_a[words], *source_b = b[0] + half * 32;
      for (int word = 0; word < words; ++word) {
        source_a[word] = a[word] + half * 32;
      }
      if (int error =
              classify_wave32<Bits>(flags, uint32_t(exec_mask >> (half * 32)),
                                    half_instruction_flags, masks + half, source_a, &source_b)) {
        return error;
      }
    }
  }
  uint64_t result = masks[0] | (uint64_t(masks[1]) << 32);

  // The mask may start at an unaligned byte within aliased VGPR storage.
  // Erase the pointer alignment before the byte copy (also for UBSan).
  __builtin_memcpy(static_cast<void *>(d), &result, sizeof result);
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// SDWA selects the raw input bits before the existing scalar/SIMD class test.
template <int Bits, typename Mask>
int classify_sdwa(uint64_t flags, Mask exec, uint64_t mode, Mask *result, const uint32_t *const *a,
                  const uint32_t *const *b) {
  constexpr uint64_t fields =
      (7u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
      (7u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT) | RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_A |
      RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_B | RJ_INTERNAL_ARITH_ALU_ABS_A |
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B;
  const unsigned sel_a = (mode >> RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) & 7;
  const unsigned sel_b = (mode >> RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT) & 7;
  if ((mode & ~fields) || sel_a == 7 || sel_b == 7 || !result ||
      (exec && (!a || !b || !a[0] || !b[0]))) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = rocjitsu::arith::validate(flags, 0,
                                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    return error;
  }
  uint64_t signs = mode & (RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_NEG_A);
  auto classify = [&](const uint32_t *const *left, const uint32_t *const *right) {
    if constexpr (sizeof(Mask) == 4) {
      return classify_wave32<Bits>(flags, exec, signs, result, left, right);
    } else {
      return classify_wave64<Bits>(flags, exec, signs, result, left, right);
    }
  };
  if (!exec || (sel_a == 6 && sel_b == 6)) {
    return classify(a, b);
  }
  if constexpr (Bits == 16) {
    if (sel_a >= 4 && sel_b >= 4) {
      // Sign extension cannot affect the low half of a selected word.
      signs |= (sel_a == 5 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |
               (sel_b == 5 ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u);
      return classify(a, b);
    }
  }
  constexpr unsigned lanes = sizeof(Mask) * 8;
  uint32_t left[lanes], right[lanes];
  for (unsigned lane = 0; lane < lanes; ++lane) {
    left[lane] = rocjitsu::arith::compare_sdwa_word(a[0][lane], sel_a,
                                                    mode & RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_A);
    right[lane] = rocjitsu::arith::compare_sdwa_word(b[0][lane], sel_b,
                                                     mode & RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_B);
  }
  const uint32_t *pa = left, *pb = right;
  return classify(&pa, &pb);
}

} // namespace

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f16_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f64_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f16_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave32 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f64_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave32<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f16_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint64_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint64_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_class_f64_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint64_t *d,
                                          const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f16_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint64_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint64_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Write the Wave64 mask of A values whose FP class is selected by B.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_class_f64_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint64_t *d,
                                           const uint32_t *const *a, const uint32_t *const *b) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return classify_wave64<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave32<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave32<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave32<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave32<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave32<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave32<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave64<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave64<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmp_class_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a,
                                                const uint32_t *const *b) {
  return classify_wave64<64>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint64_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave64<16>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint64_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave64<32>(flags, exec_mask, instruction_flags, d, a, b);
}

// Classify raw encodings; gfx12 CLASS does not report FP status.
int rj_internal_arith_v_cmpx_class_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint64_t *d,
                                                 const uint32_t *const *a,
                                                 const uint32_t *const *b) {
  return classify_wave64<64>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_cmp_class_sdwa_f16_w32_gfx10(uint64_t flags, uint32_t exec,
                                                     uint64_t modifiers, uint32_t *result,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b) {
  return classify_sdwa<16>(flags, exec, modifiers, result, a, b);
}

int rj_internal_arith_v_cmp_class_sdwa_f16_w64_gfx10(uint64_t flags, uint64_t exec,
                                                     uint64_t modifiers, uint64_t *result,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b) {
  return classify_sdwa<16>(flags, exec, modifiers, result, a, b);
}

int rj_internal_arith_v_cmp_class_sdwa_f32_w32_gfx10(uint64_t flags, uint32_t exec,
                                                     uint64_t modifiers, uint32_t *result,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b) {
  return classify_sdwa<32>(flags, exec, modifiers, result, a, b);
}

int rj_internal_arith_v_cmp_class_sdwa_f32_w64_gfx10(uint64_t flags, uint64_t exec,
                                                     uint64_t modifiers, uint64_t *result,
                                                     const uint32_t *const *a,
                                                     const uint32_t *const *b) {
  return classify_sdwa<32>(flags, exec, modifiers, result, a, b);
}
