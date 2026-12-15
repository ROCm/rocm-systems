// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Ordered/unordered floating-point predicates and optional FP exception reporting.
// Owns public entry points and their validation/dispatch policy.

// Normalize signed zeros and flush guest inputs before raw ordering; then
// apply the selected ordered/unordered predicate and optional inversion.

#include "common/validation.h"
#include "compare/float_compare_impl.h"
#include "compare/rdna_compare.h"
#include "compare/sdwa_operand.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_compare.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>
#include <utility>

namespace {
// Validate floating-point comparison controls without accessing operands or outputs.
template <int Bits> int validate_compare(uint64_t flags, uint64_t mode) {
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
      RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
      RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
      (Bits == 16 ? RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B : 0);
  if (int error = rocjitsu::arith::validate(flags, uint32_t(mode) & ~known,
                                            RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                                RJ_INTERNAL_ARITH_FP_IEEE_MODE)) {
    return error;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Read one operand's selected IEEE encoding, independently of source modifiers.
template <int Bits>
uint64_t compare_input(const uint32_t *const *source, int lane, uint64_t mode, uint32_t high) {
  uint64_t bits = source[0][lane];
  if constexpr (Bits == 64) {
    bits |= uint64_t(source[1][lane]) << 32;
  }
  if constexpr (Bits == 16) {
    bits = (bits >> (mode & high ? 16 : 0)) & 65535;
  }
  return bits;
}

// Evaluate prevalidated floating-point controls for one Wave32 or half of a Wave64.
template <int Bits, unsigned Predicate>
int evaluate_wave32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                    const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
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
      return evaluate_wave32<Bits, Predicate>(flags, exec_mask, uint32_t(mode), d, &source, b,
                                              excp_flag_user);
    }
  }
  bool flush = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  const bool report = rocjitsu::arith::reports_fp_status(flags);
#if defined(RJ_ARITH_HAVE_X86_64_V4) || defined(RJ_ARITH_HAVE_X86_64_V3)
  // Constant predicates and status-reporting comparisons take the scalar path.
  constexpr bool simd =
      Predicate != rocjitsu::arith::CompareFalse && Predicate != rocjitsu::arith::CompareTrue;
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (simd) {
    if (!report && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      *d = rocjitsu::arith::float_compare_x86_64_v4<Bits, Predicate>(mode, flush, a, b) & exec_mask;
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if constexpr (simd) {
    if (!report && rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
      *d = rocjitsu::arith::float_compare_x86_64_v3<Bits, Predicate>(mode, flush, a, b) & exec_mask;
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
  constexpr uint64_t sign = 1ULL << (Bits - 1), magnitude = sign - 1;
  constexpr uint64_t infinity = Bits == 16   ? 0x7c00
                                : Bits == 32 ? 0x7f800000
                                             : 0x7ff0000000000000ULL;
  uint32_t less = 0, equal = 0, ordered = 0, exceptions = 0;

  // Keep baseline variable shifts from introducing host FP exceptions.
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
  for (int lane = 0; lane < 32; ++lane) {
    uint64_t av = compare_input<Bits>(a, lane, mode, RJ_INTERNAL_ARITH_ALU_HIGH_A);
    uint64_t bv = compare_input<Bits>(b, lane, mode, RJ_INTERNAL_ARITH_ALU_HIGH_B);
    if (report) {
      exceptions |= rocjitsu::arith::float_compare_exceptions<Bits>(
                        av, bv, flush, mode & RJ_INTERNAL_ARITH_ALU_CLAMP) *
                    ((exec_mask >> lane) & 1);
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_A) {
      av &= magnitude;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_ABS_B) {
      bv &= magnitude;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_A) {
      av ^= sign;
    }
    if (mode & RJ_INTERNAL_ARITH_ALU_NEG_B) {
      bv ^= sign;
    }
    if (flush) {
      if (!(av & infinity)) {
        av &= sign;
      }
      if (!(bv & infinity)) {
        bv &= sign;
      }
    }
    bool ord = (av & magnitude) <= infinity && (bv & magnitude) <= infinity;
    if (!(av & magnitude)) {
      av = 0;
    }
    if (!(bv & magnitude)) {
      bv = 0;
    }
    av ^= av & sign ? (sign | magnitude) : sign;
    bv ^= bv & sign ? (sign | magnitude) : sign;
    less |= uint32_t(av < bv) << lane;
    equal |= uint32_t(av == bv) << lane;
    ordered |= uint32_t(ord) << lane;
  }
  *d = rocjitsu::arith::float_compare_result<Predicate>(less, equal, ordered) & exec_mask;
  if (report) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Validate controls before evaluating a public Wave32 comparison.
template <int Bits, unsigned Predicate>
int compare_wave32(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *d,
                   const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (exec_mask && rocjitsu::arith::reports_fp_status(flags) && !excp_flag_user) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = validate_compare<Bits>(flags, mode)) {
    return error;
  }
  return evaluate_wave32<Bits, Predicate>(flags, exec_mask, mode, d, a, b, excp_flag_user);
}

// Evaluate ordered/unordered FP predicates for Wave64. Reject invalid controls before changing
// outputs.
template <int Bits, unsigned Predicate>
int compare_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint64_t *d,
                   const uint32_t *const *a, const uint32_t *const *b, uint32_t *excp_flag_user) {
  if (exec_mask && rocjitsu::arith::reports_fp_status(flags) && !excp_flag_user) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  uint32_t masks[2] = {}, exceptions = 0;

  // Validate before source accesses or writes. Stage both halves so result or
  // exception storage may overlap sources without changing the second half.
  if (int error = validate_compare<Bits>(flags, mode)) {
    return error;
  }
  const bool report = rocjitsu::arith::reports_fp_status(flags);
  // Numeric-only waves share one SIMD dispatch. DPP, constant predicates and status
  // reporting retain the staged half-wave path.
#if defined(RJ_ARITH_HAVE_X86_64_V4) || defined(RJ_ARITH_HAVE_X86_64_V3)
  if constexpr (Predicate != rocjitsu::arith::CompareFalse &&
                Predicate != rocjitsu::arith::CompareTrue) {
    if (exec_mask && !report && !(mode >> 32)) {
      const bool flush = flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
#if defined(RJ_ARITH_HAVE_X86_64_V4)
      if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
        const uint64_t result = rocjitsu::arith::float_compare_x86_64_v4<Bits, Predicate, uint64_t>(
                                    uint32_t(mode), flush, a, b) &
                                exec_mask;
        __builtin_memcpy(static_cast<void *>(d), &result, sizeof result);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
      if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
        const uint64_t result = rocjitsu::arith::float_compare_x86_64_v3<Bits, Predicate, uint64_t>(
                                    uint32_t(mode), flush, a, b) &
                                exec_mask;
        __builtin_memcpy(static_cast<void *>(d), &result, sizeof result);
        return RJ_INTERNAL_ARITH_SUCCESS;
      }
#endif
    }
  }
#endif
  if (exec_mask) {
    for (int half = 0; half < 2; ++half) {
      uint64_t half_instruction_flags = mode;
      if (mode & RJ_INTERNAL_ARITH_DPP16) {
        uint64_t rows = (mode & RJ_INTERNAL_ARITH_DPP_ROW_MASK) >> RJ_INTERNAL_ARITH_DPP_ROW_SHIFT;
        half_instruction_flags = (mode & ~RJ_INTERNAL_ARITH_DPP_ROW_MASK) |
                                 (((rows >> (half * 2)) & 3) << RJ_INTERNAL_ARITH_DPP_ROW_SHIFT);
      }
      constexpr int words = Bits == 64 ? 2 : 1;
      const uint32_t *source_a[words], *source_b[words];
      for (int word = 0; word < words; ++word) {
        source_a[word] = a[word] + half * 32;
        source_b[word] = b[word] + half * 32;
      }
      if (int error = evaluate_wave32<Bits, Predicate>(
              flags, uint32_t(exec_mask >> (half * 32)), half_instruction_flags, masks + half,
              source_a, source_b, report ? &exceptions : nullptr)) {
        return error;
      }
    }
  }
  uint64_t result = masks[0] | (uint64_t(masks[1]) << 32);

  // The mask may start at an unaligned byte within aliased VGPR storage.
  // Erase the pointer alignment before the byte copy (also for UBSan).
  __builtin_memcpy(static_cast<void *>(d), &result, sizeof result);
  if (report && exec_mask) {
    *excp_flag_user |= exceptions;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Reuse each existing wave predicate and its classification of selected bits.
// C arrays keep Debug builds free of out-of-line std::array accessors.
template <int Bits, typename Mask, std::size_t... P>
auto compare_function(unsigned predicate, std::index_sequence<P...>) {
  if constexpr (sizeof(Mask) == 4) {
    static constexpr decltype(&compare_wave32<Bits, 0>) functions[]{&compare_wave32<Bits, P>...};
    return functions[predicate];
  } else {
    static constexpr decltype(&compare_wave64<Bits, 0>) functions[]{&compare_wave64<Bits, P>...};
    return functions[predicate];
  }
}

template <int Bits, typename Mask>
int sdwa_compare(uint64_t flags, Mask exec, uint64_t mode, Mask *result, const uint32_t *const *a,
                 const uint32_t *const *b, uint32_t *status) {
  constexpr uint32_t signs = RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                             RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B;
  constexpr uint32_t fields = (15u << RJ_INTERNAL_ARITH_CMP_SDWA_PRED_SHIFT) |
                              (7u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) |
                              (7u << RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT) |
                              RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_A | RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_B;
  const unsigned sel_a = (mode >> RJ_INTERNAL_ARITH_CMP_SDWA_SEL_A_SHIFT) & 7;
  const unsigned sel_b = (mode >> RJ_INTERNAL_ARITH_CMP_SDWA_SEL_B_SHIFT) & 7;
  const unsigned pred = (mode >> RJ_INTERNAL_ARITH_CMP_SDWA_PRED_SHIFT) & 15;
  if ((mode & ~uint64_t(signs | fields)) || sel_a == 7 || sel_b == 7 || !result ||
      (exec && rocjitsu::arith::reports_fp_status(flags) && !status)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  flags = rocjitsu::arith::pre_gfx12_compare_flags(flags, status);
  if (int err = validate_compare<Bits>(flags, mode & signs)) {
    return err;
  }
  if (!exec || ((pred == 0 || pred == 15) && !rocjitsu::arith::reports_fp_status(flags))) {
    // Masks may start at any VGPR word, so a Wave64 result is not 8-byte aligned.
    const Mask value = pred == 15 ? exec : 0;
    __builtin_memcpy(static_cast<void *>(result), &value, sizeof value);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  if (!a || !b || !a[0] || !b[0]) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  const auto function = compare_function<Bits, Mask>(pred, std::make_index_sequence<16>{});
  if constexpr (Bits == 16) {
    // WORD_0/DWORD and WORD_1 map directly onto the existing half selectors;
    // sign extension cannot change their low 16 result bits.
    if (sel_a >= 4 && sel_b >= 4) {
      const uint32_t halves = (sel_a == 5 ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |
                              (sel_b == 5 ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u);
      return function(flags, exec, (mode & signs) | halves, result, a, b, status);
    }
  } else if (sel_a == 6 && sel_b == 6) {
    return function(flags, exec, mode & signs, result, a, b, status);
  }
  uint32_t left[sizeof(Mask) * 8]{}, right[sizeof(Mask) * 8]{};
  for (unsigned lane = 0; lane < sizeof(Mask) * 8; ++lane) {
    left[lane] = rocjitsu::arith::compare_sdwa_word(a[0][lane], sel_a,
                                                    mode & RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_A);
    right[lane] = rocjitsu::arith::compare_sdwa_word(b[0][lane], sel_b,
                                                     mode & RJ_INTERNAL_ARITH_CMP_SDWA_SEXT_B);
  }
  const uint32_t *pa = left, *pb = right;
  return function(flags, exec, mode & signs, result, &pa, &pb, status);
}

} // namespace

int rj_internal_arith_v_cmp_sdwa_f16_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t modifiers,
                                               uint32_t *result, const uint32_t *const *a,
                                               const uint32_t *const *b, uint32_t *status) {
  return sdwa_compare<16>(flags, exec, modifiers, result, a, b, status);
}

int rj_internal_arith_v_cmp_sdwa_f16_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t modifiers,
                                               uint64_t *result, const uint32_t *const *a,
                                               const uint32_t *const *b, uint32_t *status) {
  return sdwa_compare<16>(flags, exec, modifiers, result, a, b, status);
}

int rj_internal_arith_v_cmp_sdwa_f32_w32_gfx10(uint64_t flags, uint32_t exec, uint64_t modifiers,
                                               uint32_t *result, const uint32_t *const *a,
                                               const uint32_t *const *b, uint32_t *status) {
  return sdwa_compare<32>(flags, exec, modifiers, result, a, b, status);
}

int rj_internal_arith_v_cmp_sdwa_f32_w64_gfx10(uint64_t flags, uint64_t exec, uint64_t modifiers,
                                               uint64_t *result, const uint32_t *const *a,
                                               const uint32_t *const *b, uint32_t *status) {
  return sdwa_compare<32>(flags, exec, modifiers, result, a, b, status);
}

namespace rocjitsu::arith {

template <int Bits, bool Truth, typename Mask>
int rdna_constant_compare_status(uint64_t flags, Mask exec, uint64_t mode, Mask *result,
                                 const uint32_t *const *a, const uint32_t *const *b,
                                 uint32_t *status) {
  constexpr unsigned predicate = Truth ? CompareTrue : CompareFalse;
  if constexpr (sizeof(Mask) == 4) {
    return compare_wave32<Bits, predicate>(flags, exec, mode, result, a, b, status);
  } else {
    return compare_wave64<Bits, predicate>(flags, exec, mode, result, a, b, status);
  }
}

template int rdna_constant_compare_status<16, false, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                               uint32_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<16, false, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                               uint64_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<16, true, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                              uint32_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<16, true, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                              uint64_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<32, false, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                               uint32_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<32, false, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                               uint64_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<32, true, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                              uint32_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<32, true, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                              uint64_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<64, false, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                               uint32_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<64, false, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                               uint64_t *, const uint32_t *const *,
                                                               const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<64, true, uint32_t>(uint64_t, uint32_t, uint64_t,
                                                              uint32_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);
template int rdna_constant_compare_status<64, true, uint64_t>(uint64_t, uint64_t, uint64_t,
                                                              uint64_t *, const uint32_t *const *,
                                                              const uint32_t *const *, uint32_t *);

} // namespace rocjitsu::arith

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f16_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<16, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<32, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f64_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave32<64, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f16_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<16, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<32, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_eq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_le_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_gt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_lg_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ge_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_o_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_u_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint64_t *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nge_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlg_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_ngt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nle_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_neq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmp_nlt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareLess>(flags, exec_mask, instruction_flags, d, a,
                                                          b, excp_flag_user);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_eq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareEqual>(flags, exec_mask, instruction_flags, d,
                                                           a, b, excp_flag_user);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_le_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareLessEqual>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_gt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareGreater>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_lg_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotEqual>(flags, exec_mask, instruction_flags,
                                                              d, a, b, excp_flag_user);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ge_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_o_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareOrdered>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_u_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareUnordered>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nge_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotGreaterEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlg_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLessGreater>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_ngt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotGreater>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nle_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLessEqual>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_neq_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotEqualUnordered>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs. FP causes accumulate only when resolved semantics request
// reporting.
int rj_internal_arith_v_cmpx_nlt_f64_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return compare_wave64<64, rocjitsu::arith::CompareNotLess>(flags, exec_mask, instruction_flags, d,
                                                             a, b, excp_flag_user);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f16_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f16_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f32_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                      uint32_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                        uint32_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                       uint32_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave32 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f64_w32(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                         uint32_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f64_w32_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f16_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f16_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f32_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_eq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_eq_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_le_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_le_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_gt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_gt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_lg_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_lg_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ge_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ge_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_o_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_o_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_u_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                      uint64_t *d, const uint32_t *const *a,
                                      const uint32_t *const *b,
                                      [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_u_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nge_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nge_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlg_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlg_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_ngt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_ngt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nle_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nle_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_neq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_neq_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmp_nlt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmp_nlt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a < b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_eq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_eq_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a <= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_le_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_le_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a > b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_gt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_gt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for ordered and a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_lg_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_lg_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for a >= b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ge_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                        uint64_t *d, const uint32_t *const *a,
                                        const uint32_t *const *b,
                                        [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ge_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for both operands ordered; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_o_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_o_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for either operand NaN; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_u_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                       uint64_t *d, const uint32_t *const *a,
                                       const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_u_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a >= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nge_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nge_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a == b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlg_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlg_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a > b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_ngt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_ngt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a <= b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nle_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nle_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for unordered or a != b; inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_neq_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_neq_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}

// Write the Wave64 mask for not (a < b); inactive lane bits are zero.
// Errors preserve outputs.
int rj_internal_arith_v_cmpx_nlt_f64_w64(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                         uint64_t *d, const uint32_t *const *a,
                                         const uint32_t *const *b,
                                         [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rj_internal_arith_v_cmpx_nlt_f64_w64_gfx12(flags, exec_mask, mode, d, a, b, nullptr);
}
