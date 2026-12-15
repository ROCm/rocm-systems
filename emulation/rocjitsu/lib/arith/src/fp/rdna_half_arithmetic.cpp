// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/alu.h"
#include "common/packed_alu.h"
#include "common/validation.h"
#include "fp/fma.h"
#include "fp/half_binary.h"
#include "fp/half_fma_scalar.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"

namespace {
enum class Operation { Add, Sub, Subrev, Mul, Fma };
using rocjitsu::arith::FpArch;

uint16_t operand(uint32_t word, uint32_t mode, unsigned index) {
  uint16_t value = word >> ((mode & (RJ_INTERNAL_ARITH_ALU_HIGH_A << index)) ? 16 : 0);
  if (mode & (RJ_INTERNAL_ARITH_ALU_ABS_A << index)) {
    value &= 0x7fff;
  }
  if (mode & (RJ_INTERNAL_ARITH_ALU_NEG_A << index)) {
    value ^= 0x8000;
  }
  return value;
}

template <Operation Op, auto Numeric, typename Mask>
int numeric_half(uint64_t flags, Mask active, uint64_t modifiers, uint32_t *const *d,
                 const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c) {
  if constexpr (Op == Operation::Fma) {
    return Numeric(flags, active, modifiers, d, a, b, c, nullptr);
  } else {
    return Numeric(flags, active, modifiers, d, a, b, nullptr);
  }
}

// Keep the reporting frame off the numeric-only entry. Packed halves select
// operands independently and contribute to the same sticky register.
template <Operation Op, bool Packed, FpArch Arch, auto Numeric, typename Mask>
[[gnu::noinline]] int reporting_half(uint64_t flags, Mask exec, uint64_t modifiers,
                                     uint32_t *const *d, const uint32_t *const *a,
                                     const uint32_t *const *b, const uint32_t *const *c,
                                     uint32_t *status) {
  using namespace rocjitsu::arith;
  auto numeric = [&](Mask active) {
    return numeric_half<Op, Numeric>(without_fp_status(flags), active, modifiers, d, a, b, c);
  };
  if (int error = numeric(Mask{0})) {
    return error;
  }
  const bool suppressed =
      (modifiers & (Packed ? RJ_INTERNAL_ARITH_PK_CLAMP : RJ_INTERNAL_ARITH_ALU_CLAMP)) ||
      (Arch == FpArch::PreGfx12 && (!(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
                                    (!Packed && (modifiers & RJ_INTERNAL_ARITH_ALU_OMOD_MASK))));
  uint32_t causes = 0;
  if (!suppressed) {
    for (Mask active = exec; active; active &= active - 1) {
      const unsigned lane = __builtin_ctzll(active);
      for (unsigned half = 0; half < (Packed ? 2u : 1u); ++half) {
        const uint32_t mode = Packed ? packed_half_instruction_flags(modifiers, half) : modifiers;
        const uint16_t x = operand(a[0][lane], mode, 0), y = operand(b[0][lane], mode, 1);
        const uint32_t output = mode & RJ_INTERNAL_ARITH_ALU_OMOD_MASK;
        if constexpr (Op == Operation::Fma) {
          half_fma_value(x, y, operand(c[0][lane], mode, 2), output, flags, &causes);
        } else if constexpr (Op == Operation::Mul) {
          half_fma_value(x, y, 0, output, flags, &causes);
        } else if constexpr (Op == Operation::Subrev) {
          half_fma_value(y, 0x3c00, x ^ 0x8000, output, flags, &causes);
        } else {
          half_fma_value(x, 0x3c00, Op == Operation::Sub ? y ^ 0x8000 : y, output, flags, &causes);
        }
      }
    }
  }
  const int error = numeric(exec);
  if (!error) {
    *status |= causes;
  }
  return error;
}

template <Operation Op, bool Packed, FpArch Arch, auto Numeric, typename Mask>
int ordinary(uint64_t flags, Mask exec, uint64_t modifiers, uint32_t *const *d,
             const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
             uint32_t *status) {
  using namespace rocjitsu::arith;
  if (rocjitsu::arith::missing_fp_status(flags, exec, status)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (modifiers >> 32) {
    if constexpr (!Packed) {
      if (!(modifiers & RJ_INTERNAL_ARITH_ALU_SDWA)) {
        return execute_routed_wave(
            flags, exec, modifiers, a, status, [&](Mask lanes, const uint32_t *const *physical) {
              return ordinary<Op, Packed, Arch, Numeric>(flags, lanes, uint32_t(modifiers), d,
                                                         physical, b, c, status);
            });
      }
    }
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (modifiers & RJ_INTERNAL_ARITH_ALU_SDWA) {
    if constexpr (Packed || Arch != FpArch::PreGfx12 || Op == Operation::Fma) {
      return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
    }
    // GFX10 SDWA supplies selected subregister operands. OMOD and CLAMP
    // retain the same numeric and exception rules as the ordinary arithmetic.
    modifiers &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  }
  if (!reports_fp_status(flags) || !exec) {
    return numeric_half<Op, Numeric>(without_fp_status(flags), exec, modifiers, d, a, b, c);
  }
  return reporting_half<Op, Packed, Arch, Numeric>(flags, exec, modifiers, d, a, b, c, status);
}
// Compact packed FMAC supports DPP. Its VOP3P relatives have no routed encoding.
template <auto Numeric, bool SplitSource = true, typename Mask>
int packed_accumulate(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                      const uint32_t *const *a, const uint32_t *const *b, uint32_t *status) {
  using namespace rocjitsu::arith;
  if (!mode) {
    return Numeric(flags, exec, 0, d, a, b, d, status);
  }
  const uint32_t signs = uint32_t(mode);
  if (!(mode >> 32) || (signs & ~(RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                                  RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B))) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  return execute_routed_wave(
      flags, exec, mode, a, status, [&](Mask active, const uint32_t *const *physical) {
        // The compact NEG bits negate the low components, while its ABS bits
        // encode high-component negation. Only A's high half follows DPP.
        const uint32_t packed_signs = signs;
        if (!SplitSource || !active) {
          return Numeric(flags, active, packed_signs, d, physical, b, d, status);
        }
        uint32_t words[sizeof(Mask) * 8]{};
        for (Mask lanes = active; lanes; lanes &= lanes - 1) {
          const unsigned lane = __builtin_ctzll(lanes);
          words[lane] = (physical[0][lane] & 0xffff0000u) | (a[0][lane] & 0xffffu);
        }
        const uint32_t *x = words;
        return Numeric(flags, active, packed_signs, d, &x, b, d, status);
      });
}
} // namespace

int rj_internal_arith_v_add_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Add, false, FpArch::PreGfx12, rj_internal_arith_v_add_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_add_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Add, false, FpArch::PreGfx12, rj_internal_arith_v_add_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_add_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Add, false, FpArch::Gfx12, rocjitsu::arith::gfx12_add_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_add_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Add, false, FpArch::Gfx12, rocjitsu::arith::gfx12_add_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_sub_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Sub, false, FpArch::PreGfx12, rj_internal_arith_v_sub_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_sub_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Sub, false, FpArch::PreGfx12, rj_internal_arith_v_sub_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_sub_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Sub, false, FpArch::Gfx12, rocjitsu::arith::gfx12_sub_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_sub_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Sub, false, FpArch::Gfx12, rocjitsu::arith::gfx12_sub_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_subrev_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Subrev, false, FpArch::PreGfx12, rj_internal_arith_v_subrev_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_subrev_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Subrev, false, FpArch::PreGfx12, rj_internal_arith_v_subrev_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_subrev_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Subrev, false, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_subrev_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_subrev_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Subrev, false, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_subrev_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_mul_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Mul, false, FpArch::PreGfx12, rj_internal_arith_v_mul_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_mul_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return ordinary<Operation::Mul, false, FpArch::PreGfx12, rj_internal_arith_v_mul_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_mul_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Mul, false, FpArch::Gfx12, rocjitsu::arith::gfx12_mul_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_mul_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return ordinary<Operation::Mul, false, FpArch::Gfx12, rocjitsu::arith::gfx12_mul_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_fma_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return ordinary<Operation::Fma, false, FpArch::PreGfx12, rj_internal_arith_v_fma_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_fma_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          const uint32_t *const *c, uint32_t *trapsts) {
  return ordinary<Operation::Fma, false, FpArch::PreGfx12, rj_internal_arith_v_fma_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_fma_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user) {
  return ordinary<Operation::Fma, false, FpArch::Gfx12, rocjitsu::arith::gfx12_fma_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_fma_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            const uint32_t *const *c, uint32_t *excp_flag_user) {
  return ordinary<Operation::Fma, false, FpArch::Gfx12, rocjitsu::arith::gfx12_fma_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_pk_add_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Add, true, FpArch::PreGfx12, rj_internal_arith_v_pk_add_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_pk_add_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Add, true, FpArch::PreGfx12, rj_internal_arith_v_pk_add_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_pk_add_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Add, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_add_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_pk_add_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Add, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_add_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Mul, true, FpArch::PreGfx12, rj_internal_arith_v_pk_mul_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_pk_mul_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return ordinary<Operation::Mul, true, FpArch::PreGfx12, rj_internal_arith_v_pk_mul_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, trapsts);
}

int rj_internal_arith_v_pk_mul_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Mul, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_mul_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_pk_mul_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return ordinary<Operation::Mul, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_mul_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, nullptr, excp_flag_user);
}

int rj_internal_arith_v_pk_fma_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return ordinary<Operation::Fma, true, FpArch::PreGfx12, rj_internal_arith_v_pk_fma_f16_w32>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_pk_fma_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             const uint32_t *const *c, uint32_t *trapsts) {
  return ordinary<Operation::Fma, true, FpArch::PreGfx12, rj_internal_arith_v_pk_fma_f16_w64>(
      flags, exec_mask, instruction_flags, d, a, b, c, trapsts);
}

int rj_internal_arith_v_pk_fma_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return ordinary<Operation::Fma, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_fma_f16_w32_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_pk_fma_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               const uint32_t *const *c, uint32_t *excp_flag_user) {
  return ordinary<Operation::Fma, true, FpArch::Gfx12,
                  rocjitsu::arith::gfx12_pk_fma_f16_w64_numeric>(
      flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w32_gfx11, false>(flags, exec_mask, mode,
                                                                            d, a, b, trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx11(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w32_gfx11>(flags, exec_mask, mode, d, a,
                                                                     b, trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w32_gfx1201(uint64_t flags, uint32_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                uint32_t *excp_flag_user) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w32_gfx1201>(flags, exec_mask, mode, d, a,
                                                                       b, excp_flag_user);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w64_gfx11, false>(flags, exec_mask, mode,
                                                                            d, a, b, trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx11(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                              uint32_t *const *d, const uint32_t *const *a,
                                              const uint32_t *const *b, uint32_t *trapsts) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w64_gfx11>(flags, exec_mask, mode, d, a,
                                                                     b, trapsts);
}

int rj_internal_arith_v_pk_fmac_f16_w64_gfx1201(uint64_t flags, uint64_t exec_mask, uint64_t mode,
                                                uint32_t *const *d, const uint32_t *const *a,
                                                const uint32_t *const *b,
                                                uint32_t *excp_flag_user) {
  return packed_accumulate<rj_internal_arith_v_pk_fma_f16_w64_gfx1201>(flags, exec_mask, mode, d, a,
                                                                       b, excp_flag_user);
}
