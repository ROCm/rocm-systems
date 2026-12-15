// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Gfx950 (MI350X) floating-point comparisons and DX10_CLAMP-gated TRAPSTS. Numeric predicates
// delegate to scalar/AVX2/AVX-512 backends; when DX10_CLAMP is disabled
// (RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF), mode 3 accumulate float_compare_exceptions across all 16
// predicates, including constant F and T.

#include "common/validation.h"
#include "compare/float_compare_impl.h"
#include "register/dpp.h"
#include "rj_arith/rj_arith.h"

#include <stdint.h>

namespace {
template <typename Mask>
using CompareFn = int (*)(uint64_t, Mask, uint64_t, Mask *, const uint32_t *const *,
                          const uint32_t *const *, uint32_t *);

[[gnu::always_inline]] inline uint64_t resolve_gfx950_flags(uint64_t flags) {
  const bool dx10_clamp_off = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) != 0;
  flags = flags & ~RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  return dx10_clamp_off ? flags : rocjitsu::arith::without_fp_status(flags);
}

// Delegate relational predicates to the gfx12 comparator after resolving DX10_CLAMP.
template <typename Mask>
[[gnu::always_inline]] inline int
compare_relational_gfx950(uint64_t flags, Mask exec_mask, uint64_t mode, Mask *d,
                          const uint32_t *const *a, const uint32_t *const *b, uint32_t *trapsts,
                          CompareFn<Mask> target) {
  return target(resolve_gfx950_flags(flags), exec_mask, mode, d, a, b, trapsts);
}

// Read one lane's raw IEEE bits from half-wave pointers after optional DPP routing.
template <int Bits>
uint64_t constant_compare_operand(const uint32_t *word0, [[maybe_unused]] const uint32_t *word1,
                                  int lane, [[maybe_unused]] bool high) {
  if constexpr (Bits == 64) {
    return uint64_t(word0[lane]) | (uint64_t(word1[lane]) << 32);
  }
  if constexpr (Bits == 16) {
    return (word0[lane] >> (high ? 16 : 0)) & 0xffffU;
  }
  return word0[lane];
}

// Evaluate constant F/T predicates when reporting with DX10_CLAMP disabled.
// Stage the numeric result and all operand reads before writing aliased outputs.
template <int Bits, int Lanes, typename Mask>
[[gnu::noinline]] int compare_constant_gfx950_status(uint64_t flags, Mask exec_mask, uint64_t mode,
                                                     Mask *d, const uint32_t *const *a,
                                                     const uint32_t *const *b, uint32_t *trapsts,
                                                     CompareFn<Mask> numeric) {
  Mask result = 0;
  if (int error = numeric(rocjitsu::arith::without_fp_status(flags), exec_mask, mode, &result,
                          nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t exceptions = 0;
  if (exec_mask) {
    const bool flush = (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) != 0;
    const bool signaling = (mode & RJ_INTERNAL_ARITH_ALU_CLAMP) != 0;
    for (int base = 0; base < Lanes; base += 32) {
      uint32_t half_exec = uint32_t(exec_mask >> base);
      if (!half_exec) {
        continue;
      }
      const uint32_t *a0 = a[0] + base;
      const uint32_t *b0 = b[0] + base;
      const uint32_t *a1 = Bits == 64 ? a[1] + base : nullptr;
      const uint32_t *b1 = Bits == 64 ? b[1] + base : nullptr;
      uint32_t permuted[32];
      if constexpr (Bits != 64) {
        if (mode >> 32) {
          if (mode & RJ_INTERNAL_ARITH_DPP8) {
            rocjitsu::arith::dpp8_source(flags, half_exec, mode, permuted, a0);
          } else {
            const uint64_t routing =
                rocjitsu::arith::dpp_half_wave_instruction_flags(mode, base / 32);
            half_exec = rocjitsu::arith::dpp16_source(flags, half_exec, routing, permuted, a0);
          }
          a0 = permuted;
        }
      }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
      for (int lane = 0; lane < 32; ++lane) {
        if (!((half_exec >> lane) & 1)) {
          continue;
        }
        const uint64_t av = constant_compare_operand<Bits>(
            a0, a1, lane, (mode & RJ_INTERNAL_ARITH_ALU_HIGH_A) != 0);
        const uint64_t bv = constant_compare_operand<Bits>(
            b0, b1, lane, (mode & RJ_INTERNAL_ARITH_ALU_HIGH_B) != 0);
        exceptions |= rocjitsu::arith::float_compare_exceptions<Bits>(av, bv, flush, signaling);
      }
    }
  }
  __builtin_memcpy(static_cast<void *>(d), &result, sizeof result);
  *trapsts |= exceptions;
  return RJ_INTERNAL_ARITH_SUCCESS;
}

template <int Bits, int Lanes, typename Mask>
[[gnu::always_inline]] inline int
compare_constant_gfx950(uint64_t flags, Mask exec_mask, uint64_t mode, Mask *d,
                        const uint32_t *const *a, const uint32_t *const *b, uint32_t *trapsts,
                        CompareFn<Mask> numeric) {
  flags = resolve_gfx950_flags(flags);
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return compare_constant_gfx950_status<Bits, Lanes>(flags, exec_mask, mode, d, a, b, trapsts,
                                                       numeric);
  }
  return numeric(flags, exec_mask, mode, d, a, b, trapsts);
}
} // namespace

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f16_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<16, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f16_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f16_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<16, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f16_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f16_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<16, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f16_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f16_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f16_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f16_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f16_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f16_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<16, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f16_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f32_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f32_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f32_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f32_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f32_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f32_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f32_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f32_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<32, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f32_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<32, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f32_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f64_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_f_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_f_f64_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_eq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_eq_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_le_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_le_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_gt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_gt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_lg_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_lg_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ge_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ge_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_o_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_o_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_u_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_u_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nge_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nge_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlg_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlg_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_ngt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_ngt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nle_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nle_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_neq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_neq_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_nlt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmp_nlt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f64_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmp_t_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint64_t *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return compare_constant_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmp_t_f64_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f64_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_f_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_f_f64_w64);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_eq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_eq_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_le_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_le_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_gt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_gt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_lg_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_lg_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ge_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint64_t *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ge_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_o_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_o_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_u_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_u_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nge_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nge_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlg_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlg_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_ngt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_ngt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nle_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nle_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_neq_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_neq_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f64_w32_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_nlt_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint64_t *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                uint32_t *trapsts) {
  return compare_relational_gfx950(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                   rj_internal_arith_v_cmpx_nlt_f64_w64_gfx12);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f64_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<64, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f64_w32);
}

// Write the predicate mask and accumulate calibrated gfx950 TRAPSTS causes.
int rj_internal_arith_v_cmpx_t_f64_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint64_t *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return compare_constant_gfx950<64, 64>(flags, exec_mask, instruction_flags, d, a, b, trapsts,
                                         rj_internal_arith_v_cmpx_t_f64_w64);
}
