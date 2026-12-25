// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Packed FP32 arithmetic over two VGPRs per operand. Selectors address whole
// FP32 words; both results are staged before publishing potentially aliased outputs.

#include "common/packed_alu.h"
#include "common/simd.h"
#include "common/validation.h"
#include "fp/binary.h"
#include "fp/fma_exceptions.h"
#include "fp/mul_exceptions.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {
enum class Operation { Add, Mul, Fma };

#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
// Execute a validated Loose result through the existing numeric kernel, avoiding nested
// public validation and dispatch. Return false when no SIMD backend is available.
template <Operation Op>
bool try_loose_simd(uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                    const uint32_t *a, const uint32_t *b, const uint32_t *c) {
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
    if constexpr (Op == Operation::Fma) {
      rocjitsu::arith::fma_x86_64_v4(flags, exec_mask, mode, d, a, b, c);
    } else {
      constexpr auto operation =
          Op == Operation::Add ? rocjitsu::arith::Binary::Add : rocjitsu::arith::Binary::Mul;
      rocjitsu::arith::binary_x86_64_v4(operation, flags, exec_mask, mode, d, a, b);
    }
    return true;
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    if constexpr (Op == Operation::Fma) {
      rocjitsu::arith::fma_x86_64_v3(flags, exec_mask, mode, d, a, b, c);
    } else {
      constexpr auto operation =
          Op == Operation::Add ? rocjitsu::arith::Binary::Add : rocjitsu::arith::Binary::Mul;
      rocjitsu::arith::binary_x86_64_v3(operation, flags, exec_mask, mode, d, a, b);
    }
    return true;
  }
#endif
  return false;
}

#endif

// Evaluate both selected FP32 results without changing host FP controls.
template <int Lanes, bool OldCdna, Operation Op = Operation::Fma>
int packed_arithmetic(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                      const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
                      uint32_t *status = nullptr) {
  constexpr uint64_t guest =
      rocjitsu::arith::kFmaGuestFpFlags | (OldCdna ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  constexpr uint32_t all_modifiers =
      RJ_INTERNAL_ARITH_PK_NEG_LO_A | RJ_INTERNAL_ARITH_PK_NEG_LO_B |
      RJ_INTERNAL_ARITH_PK_NEG_LO_C | RJ_INTERNAL_ARITH_PK_NEG_HI_A |
      RJ_INTERNAL_ARITH_PK_NEG_HI_B | RJ_INTERNAL_ARITH_PK_NEG_HI_C | RJ_INTERNAL_ARITH_PK_CLAMP |
      RJ_INTERNAL_ARITH_PK_LO_A_HIGH | RJ_INTERNAL_ARITH_PK_LO_B_HIGH |
      RJ_INTERNAL_ARITH_PK_LO_C_HIGH | RJ_INTERNAL_ARITH_PK_HI_A_LOW |
      RJ_INTERNAL_ARITH_PK_HI_B_LOW | RJ_INTERNAL_ARITH_PK_HI_C_LOW;
  constexpr uint32_t c_modifiers = RJ_INTERNAL_ARITH_PK_NEG_LO_C | RJ_INTERNAL_ARITH_PK_NEG_HI_C |
                                   RJ_INTERNAL_ARITH_PK_LO_C_HIGH | RJ_INTERNAL_ARITH_PK_HI_C_LOW;
  constexpr uint32_t known = Op == Operation::Fma ? all_modifiers : all_modifiers & ~c_modifiers;
  if (int error = rocjitsu::arith::validate(flags, mode & ~uint64_t(known), guest)) {
    return error;
  }
  if constexpr (!OldCdna) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) >=
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
  } else if (rocjitsu::arith::missing_fp_status(flags, exec_mask, status)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  const bool report_status = OldCdna && rocjitsu::arith::reports_fp_status(flags);
  const bool accumulate_causes = report_status &&
                                 (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) != 0 &&
                                 !(mode & RJ_INTERNAL_ARITH_PK_CLAMP);
  const uint64_t status_flags = rocjitsu::arith::without_fp_status(flags);
  uint64_t numeric_flags = status_flags;
  if constexpr (!OldCdna) {
    numeric_flags =
        (numeric_flags & ~RJ_INTERNAL_ARITH_SEMANTICS_MASK) | RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;
  }
  // Packed ADD flushes after FP32 rounding, whereas exact gfx942/gfx950 MUL (calibrated on
  // MI300X and MI350X) keeps V_MUL_F32's rule: tininess after rounding to 24 bits with an
  // unbounded exponent, so (1 - 2^-24) * 2^-126 flushes although it rounds to 2^-126.
  const bool flush_output =
      (numeric_flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS) &&
      !(OldCdna && Op == Operation::Mul && rocjitsu::arith::is_exact(numeric_flags));
  if constexpr (Op != Operation::Fma) {
    // gfx1250 always quiets signaling NaNs; gfx942/gfx950 honor MODE.IEEE.
    numeric_flags =
        (numeric_flags & ~(flush_output ? RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0)) |
        (OldCdna ? 0 : RJ_INTERNAL_ARITH_FP_IEEE_MODE);
  }
  uint32_t result[2][Lanes];
  uint32_t causes = 0;
  for (int word = 0; word < 2; ++word) {
    const uint32_t selected = word ? (~(mode >> 10) & 7) : ((mode >> 7) & 7);
    const uint32_t arithmetic =
        rocjitsu::arith::packed_half_instruction_flags(uint32_t(mode), word) &
        ~(RJ_INTERNAL_ARITH_ALU_HIGH_A | RJ_INTERNAL_ARITH_ALU_HIGH_B |
          RJ_INTERNAL_ARITH_ALU_HIGH_C);
    for (int first = 0; first < Lanes; first += 32) {
      const uint32_t block_exec_mask = uint32_t(exec_mask >> first);
      if (!block_exec_mask) {
        continue;
      }
      uint32_t *out[] = {result[word] + first};
      const uint32_t *x[] = {a[selected & 1] + first};
      const uint32_t *y[] = {b[(selected >> 1) & 1] + first};
      int error;
      const uint32_t *z = Op == Operation::Fma ? c[(selected >> 2) & 1] + first : nullptr;
      if constexpr (OldCdna) {
        if (accumulate_causes) {
          for (uint32_t active = block_exec_mask; active; active &= active - 1) {
            const int lane = __builtin_ctz(active);
            if constexpr (Op == Operation::Fma) {
              causes |= rocjitsu::arith::fma_exceptions_f32(x[0][lane], y[0][lane], z[lane],
                                                            status_flags, arithmetic);
            } else if constexpr (Op == Operation::Add) {
              causes |= rocjitsu::arith::add_exceptions_f32<rocjitsu::arith::Binary::Add>(
                  x[0][lane], y[0][lane], status_flags, arithmetic);
            } else {
              causes |= rocjitsu::arith::mul_exceptions_f32(x[0][lane], y[0][lane], status_flags,
                                                            arithmetic);
            }
          }
        }
      }
#if defined(RJ_ARITH_HAVE_X86_64_V3) || defined(RJ_ARITH_HAVE_X86_64_V4)
      if (!rocjitsu::arith::is_exact(numeric_flags) &&
          try_loose_simd<Op>(numeric_flags, block_exec_mask, arithmetic, *out, *x, *y, z)) {
        error = RJ_INTERNAL_ARITH_SUCCESS;
      } else
#endif
          if constexpr (Op == Operation::Fma) {
        error =
            OldCdna
                ? rj_internal_arith_v_fma_f32_w32(numeric_flags, block_exec_mask, arithmetic,
                                                  out[0], x[0], y[0], z, nullptr)
                : rj_internal_arith_v_fma_f32_w32_gfx12(numeric_flags, block_exec_mask, arithmetic,
                                                        out[0], x[0], y[0], z, nullptr);
      } else if constexpr (Op == Operation::Add) {
        error = OldCdna ? rj_internal_arith_v_add_f32_w32(numeric_flags, block_exec_mask,
                                                          arithmetic, out[0], x[0], y[0], nullptr)
                        : rj_internal_arith_v_add_f32_w32_gfx12(numeric_flags, block_exec_mask,
                                                                arithmetic, out[0], x[0], y[0],
                                                                nullptr);
      } else {
        error = OldCdna ? rj_internal_arith_v_mul_f32_w32(numeric_flags, block_exec_mask,
                                                          arithmetic, out[0], x[0], y[0], nullptr)
                        : rj_internal_arith_v_mul_f32_w32_gfx12(numeric_flags, block_exec_mask,
                                                                arithmetic, out[0], x[0], y[0],
                                                                nullptr);
      }
      if (error) {
        return error;
      }
    }
  }
  // Staging both words also preserves cross-word selectors when D overlaps a source.
  for (int word = 0; word < 2; ++word) {
    for (int lane = 0; lane < Lanes; ++lane) {
      if ((exec_mask >> lane) & 1) {
        uint32_t value = result[word][lane];
        if constexpr (Op != Operation::Fma) {
          if (flush_output && !(value & 0x7f800000U)) {
            value &= 0x80000000U;
          }
        }
        d[word][lane] = value;
      }
    }
  }
  if constexpr (OldCdna) {
    if (report_status) {
      *status |= causes;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}
} // namespace

// Evaluate selected packed FP32 results, preserving inactive lanes and input aliases.
int rj_internal_arith_v_pk_fma_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return packed_arithmetic<32, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Evaluate selected packed FP32 results, preserving inactive lanes and input aliases.
int rj_internal_arith_v_pk_fma_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return packed_arithmetic<64, true>(flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

// Evaluate selected packed FP32 results, preserving inactive lanes and input aliases.
int rj_internal_arith_v_pk_fma_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  return packed_arithmetic<32, false>(flags, exec_mask, instruction_flags, d, a, b, c);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_add_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<32, true, Operation::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_add_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<64, true, Operation::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_add_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  return packed_arithmetic<32, false, Operation::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                      nullptr);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_mul_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<32, true, Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_mul_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<64, true, Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

// Evaluate paired FP32 results, preserving inactive lanes and source aliases.
int rj_internal_arith_v_pk_mul_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               [[maybe_unused]] uint32_t *excp_flag_user) {
  return packed_arithmetic<32, false, Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                      nullptr);
}

int rj_internal_arith_v_pk_fma_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return packed_arithmetic<32, true, Operation::Fma>(flags, exec_mask, instruction_flags, d, a, b,
                                                     c, trapsts);
}

int rj_internal_arith_v_pk_fma_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              const uint32_t *const *c, uint32_t *trapsts) {
  return packed_arithmetic<64, true, Operation::Fma>(flags, exec_mask, instruction_flags, d, a, b,
                                                     c, trapsts);
}

int rj_internal_arith_v_pk_add_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<32, true, Operation::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

int rj_internal_arith_v_pk_add_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<64, true, Operation::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

int rj_internal_arith_v_pk_mul_f32_w32_gfx950(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<32, true, Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}

int rj_internal_arith_v_pk_mul_f32_w64_gfx950(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *trapsts) {
  return packed_arithmetic<64, true, Operation::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                     nullptr, trapsts);
}
