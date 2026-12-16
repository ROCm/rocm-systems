// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 add/subtract/multiply and DX9-zero multiplication and min/max selection.
// Owns public entry points and their validation/dispatch policy.

#include "fp/binary.h"
#include "common/alu.h"
#include "common/sdwa_dispatch.h"
#include "common/validation.h"
#include "fp/binary_impl.h"
#include "fp/fma_exceptions.h"
#include "fp/minmax_impl.h"
#include "fp/mul_exceptions.h"
#include "fp/rdna_dx9.h"
#include "fp/selection_status.h"
#include "register/dpp.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <stdint.h>

namespace {

// The legacy numeric kernel has a restricted embedded status path. Full GFX12
// ADD/MUL reporting is handled by binary_policy before numeric dispatch.
template <bool Rdna3> bool mul_status_supported(uint64_t flags, uint64_t instruction_flags) {
  return !Rdna3 &&
         !(flags & (RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                    RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) &&
         !(instruction_flags & (RJ_INTERNAL_ARITH_ALU_OMOD_MASK | RJ_INTERNAL_ARITH_ALU_CLAMP));
}

// rocjitsu fp_mode::arithmetic defines ADD as FMA(A, 1, B) and MUL as
// FMA(A, B, a zero with the product sign). Reuse rj-arith's existing integer FMA
// model, including modifiers and tiny-result scaling, without host FP changes.
template <bool Multiply, bool Rdna3>
[[gnu::noinline]] int binary_exact(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                                   uint32_t *const *d, const uint32_t *const *a,
                                   const uint32_t *const *b, uint32_t *state) {
  uint32_t extra[32];
  const uint32_t *source = extra;
  auto fma = Rdna3 ? rj_internal_arith_v_fma_f32_w32 : rj_internal_arith_v_fma_f32_w32_gfx12;
  if constexpr (Multiply) {
    for (int lane = 0; lane < 32; ++lane) {
      uint32_t x = instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_A ? 0 : a[0][lane];
      uint32_t y = instruction_flags & RJ_INTERNAL_ARITH_ALU_ABS_B ? 0 : b[0][lane];
      uint32_t negate = ((instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_A) ? 0x80000000U : 0) ^
                        ((instruction_flags & RJ_INTERNAL_ARITH_ALU_NEG_B) ? 0x80000000U : 0);
      extra[lane] = (x ^ y ^ negate) & 0x80000000U;
    }
    uint32_t causes = 0;
    if (rocjitsu::arith::reports_fp_status(flags)) {
      for (int lane = 0; lane < 32; ++lane) {
        if ((exec_mask >> lane) & 1) {
          causes |=
              rocjitsu::arith::mul_exceptions_f32(a[0][lane], b[0][lane], flags, instruction_flags);
        }
      }
    }
    const int error = fma(rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags,
                          d, a, b, &source, nullptr);
    if (!error && rocjitsu::arith::reports_fp_status(flags)) {
      *state |= causes;
    }
    return error;
  } else {
    for (auto &value : extra) {
      value = 0x3f800000U;
    }
    const uint32_t b_modifiers = RJ_INTERNAL_ARITH_ALU_ABS_B | RJ_INTERNAL_ARITH_ALU_NEG_B;
    instruction_flags =
        (instruction_flags & ~b_modifiers) | ((instruction_flags & b_modifiers) << 1);
    return fma(rocjitsu::arith::without_fp_status(flags), exec_mask, instruction_flags, d, a,
               &source, b, nullptr);
  }
}

// rocjitsu MUL_LEGACY applies guest input flushing, then returns +0 if either
// operand is zero. Evaluate FMA(A, B, signed zero) for the remaining
// arithmetic; integer source preparation avoids host DAZ and invalid exceptions.
template <bool Rdna3>
int multiply_dx9_exact(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                       uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b) {
  uint32_t input[2][32];
  for (int lane = 0; lane < 32; ++lane) {
    for (int operand = 0; operand < 2; ++operand) {
      uint32_t value = (operand ? b : a)[0][lane];
      if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_ABS_A << operand)) {
        value &= 0x7fffffffU;
      }
      if (instruction_flags & (RJ_INTERNAL_ARITH_ALU_NEG_A << operand)) {
        value ^= 0x80000000U;
      }
      if ((flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) && !(value & 0x7f800000U)) {
        value &= 0x80000000U;
      }
      input[operand][lane] = value;
    }
    if (!(input[0][lane] & 0x7fffffffU) || !(input[1][lane] & 0x7fffffffU)) {
      input[0][lane] = 0;
      input[1][lane] = 0x3f800000U;
    }
  }
  const uint32_t *x = input[0], *y = input[1];
  return binary_exact<true, Rdna3>(
      flags, exec_mask,
      instruction_flags & (RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP), d, &x,
      &y, nullptr);
}

// Subtraction negates the selected source without reordering operands: NaN
// priority follows A then B, including SUBREV. Reuse ADD's guest arithmetic.
template <bool Reverse, bool Rdna3>
int subtract_exact(uint64_t flags, uint32_t exec_mask, uint32_t instruction_flags,
                   uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b) {
  instruction_flags ^= Reverse ? RJ_INTERNAL_ARITH_ALU_NEG_A : RJ_INTERNAL_ARITH_ALU_NEG_B;
  return binary_exact<false, Rdna3>(flags, exec_mask, instruction_flags, d, a, b, nullptr);
}

// Evaluate FP32 binary arithmetic for the selected lanes. Reject invalid controls before
// changing outputs.
template <rocjitsu::arith::Binary Op, bool Rdna3 = false>
int binary(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
           const uint32_t *const *a, const uint32_t *const *b, uint32_t *state = nullptr) {
  if (rocjitsu::arith::reports_fp_status(flags) &&
      !mul_status_supported<Rdna3>(flags, instruction_flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  if (instruction_flags >> 32) {
    return rocjitsu::arith::execute_dpp(flags, exec_mask, instruction_flags, a,
                                        [&](uint32_t exec_mask, const uint32_t *const *source) {
                                          return binary<Op, Rdna3>(flags, exec_mask,
                                                                   uint32_t(instruction_flags), d,
                                                                   source, b, state);
                                        });
  }

  const uint32_t known = RJ_INTERNAL_ARITH_ALU_NEG_A | RJ_INTERNAL_ARITH_ALU_NEG_B |
                         RJ_INTERNAL_ARITH_ALU_ABS_A | RJ_INTERNAL_ARITH_ALU_ABS_B |
                         RJ_INTERNAL_ARITH_ALU_OMOD_HALF | RJ_INTERNAL_ARITH_ALU_CLAMP;
  constexpr uint64_t fp_flags = RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS |
                                RJ_INTERNAL_ARITH_FP_IEEE_MODE | RJ_INTERNAL_ARITH_FP_ROUND_MASK |
                                (Rdna3 ? RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF : 0);
  constexpr bool arithmetic = rocjitsu::arith::is_arithmetic(Op);
  if (int error = rocjitsu::arith::validate(flags, instruction_flags & ~known, fp_flags)) {
    return error;
  }
  if (!(arithmetic) &&
      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) > RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
  }

  // RDNA3 ignores output scaling when denormal outputs are preserved or IEEE
  // mode is enabled. RDNA4 applies it independently of either guest setting.
  if constexpr (Rdna3) {
    instruction_flags = rocjitsu::arith::rdna3_output_modifiers(flags, instruction_flags);
  }
  if (exec_mask == 0) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if constexpr (Op == rocjitsu::arith::Binary::Add || Op == rocjitsu::arith::Binary::Sub ||
                Op == rocjitsu::arith::Binary::Subrev) {
    if (rocjitsu::arith::is_exact(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3) &&
        rocjitsu::arith::binary_exact_x86_64_v3(Op, flags, exec_mask, uint32_t(instruction_flags),
                                                d[0], a[0], b[0])) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (Op == rocjitsu::arith::Binary::Mul || Op == rocjitsu::arith::Binary::MulDx9Zero) {
    if (rocjitsu::arith::is_exact(flags) &&
        rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4) &&
        rocjitsu::arith::mul_exact_x86_64_v4(flags, exec_mask, uint32_t(instruction_flags), d[0],
                                             a[0], b[0], state,
                                             Op == rocjitsu::arith::Binary::MulDx9Zero)) {
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
  if constexpr (Op == rocjitsu::arith::Binary::Add || Op == rocjitsu::arith::Binary::Mul) {
    if (rocjitsu::arith::is_exact(flags)) {
      return binary_exact<Op == rocjitsu::arith::Binary::Mul, Rdna3>(
          flags, exec_mask, uint32_t(instruction_flags), d, a, b, state);
    }
  }
  if constexpr (Op == rocjitsu::arith::Binary::MulDx9Zero) {
    if (rocjitsu::arith::is_exact(flags)) {
      return multiply_dx9_exact<Rdna3>(flags, exec_mask, uint32_t(instruction_flags), d, a, b);
    }
  }
  if constexpr (Op == rocjitsu::arith::Binary::Sub || Op == rocjitsu::arith::Binary::Subrev) {
    if (rocjitsu::arith::is_exact(flags)) {
      return subtract_exact<Op == rocjitsu::arith::Binary::Subrev, Rdna3>(
          flags, exec_mask, uint32_t(instruction_flags), d, a, b);
    }
  }
#if defined(RJ_ARITH_HAVE_X86_64_V4)
  if constexpr (arithmetic) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::binary_x86_64_v4(Op, flags, exec_mask, uint32_t(instruction_flags), d[0],
                                        a[0], b[0]);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
  if constexpr (rocjitsu::arith::is_selection(Op)) {
    if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V4)) {
      rocjitsu::arith::selection_f32_x86_64_v4(Op, flags, exec_mask, instruction_flags, d, a, b);
      return RJ_INTERNAL_ARITH_SUCCESS;
    }
  }
#endif
#if defined(RJ_ARITH_HAVE_X86_64_V3)
  if (rocjitsu::arith::cpu_level_at_least(flags, RJ_INTERNAL_CPU_X86_64_V3)) {
    rocjitsu::arith::binary_x86_64_v3(Op, flags, exec_mask, instruction_flags, d[0], a[0], b[0]);
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
#endif
  uint32_t result[32];
  for (int lane = 0; lane < 32; ++lane) {
    float x = rocjitsu::arith::alu_input(a[0][lane], instruction_flags),
          y = rocjitsu::arith::alu_input(b[0][lane], instruction_flags >> 1);
    if (flags & RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS) {
      x = rocjitsu::arith::flush_denorm_f32(x);
      y = rocjitsu::arith::flush_denorm_f32(y);
    }
    float value;
    if constexpr (Op == rocjitsu::arith::Binary::Add) {
      value = x + y;
    }
    if constexpr (Op == rocjitsu::arith::Binary::Sub) {
      value = x - y;
    }
    if constexpr (Op == rocjitsu::arith::Binary::Subrev) {
      value = y - x;
    }
    if constexpr (Op == rocjitsu::arith::Binary::MulDx9Zero) {
      value = (x == 0 || y == 0) ? 0.0f : x * y;
    }
    if constexpr (Op == rocjitsu::arith::Binary::Mul) {
      value = x * y;
    }
    if constexpr (Op == rocjitsu::arith::Binary::MinNum) {
      value = rocjitsu::arith::minmax<false, false>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Binary::MaxNum) {
      value = rocjitsu::arith::minmax<true, false>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Binary::Minimum) {
      value = rocjitsu::arith::minmax<false, true>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Binary::Maximum) {
      value = rocjitsu::arith::minmax<true, true>(x, y);
    }
    if constexpr (Op == rocjitsu::arith::Binary::MinLegacyCdna ||
                  Op == rocjitsu::arith::Binary::MaxLegacyCdna ||
                  Op == rocjitsu::arith::Binary::MinLegacy ||
                  Op == rocjitsu::arith::Binary::MaxLegacy) {
      value = rocjitsu::arith::minmax_legacy < Op == rocjitsu::arith::Binary::MaxLegacy ||
              Op == rocjitsu::arith::Binary::MaxLegacyCdna,
      Op != rocjitsu::arith::Binary::MinLegacyCdna &&
          Op != rocjitsu::arith::Binary::MaxLegacyCdna >
                    (x, y, flags & RJ_INTERNAL_ARITH_FP_IEEE_MODE);
    }
    value = rocjitsu::arith::as_float(rocjitsu::arith::scale_omod_f32_bits(
        rocjitsu::arith::as_bits(value), (instruction_flags >> 6) & 3,
        unsigned((flags & RJ_INTERNAL_ARITH_FP_ROUND_MASK) >> 24)));
    const bool preserve_nan = (flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) &&
                              (rocjitsu::arith::as_bits(value) & 0x7fffffffU) > 0x7f800000U;
    value = rocjitsu::arith::alu_output(
        value, instruction_flags & ~(RJ_INTERNAL_ARITH_ALU_OMOD_HALF |
                                     (preserve_nan ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0)));
    if (arithmetic && (flags & RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) {
      value = rocjitsu::arith::flush_denorm_f32(value);
    }
    result[lane] = rocjitsu::arith::as_bits(value);
  }
  for (int lane = 0; lane < 32; ++lane) {
    if ((exec_mask >> lane) & 1) {
      d[0][lane] = result[lane];
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Evaluate FP32 binary arithmetic for Wave64. Reject invalid controls before changing outputs.
template <rocjitsu::arith::Binary Op, bool Rdna3 = false>
int binary_wave64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                  uint32_t *const *d, const uint32_t *const *a, const uint32_t *const *b,
                  uint32_t *state = nullptr) {
  // Validate before either Wave64 half can modify outputs, even when EXEC is empty.
  if (int error =
          binary<Op, Rdna3>(flags, 0, instruction_flags, nullptr, nullptr, nullptr, state)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  for (int half = 0; half < 2; ++half) {
    uint64_t half_instruction_flags =
        rocjitsu::arith::dpp_half_wave_instruction_flags(instruction_flags, half);
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32;
    if (int error = binary<Op, Rdna3>(flags, uint32_t(exec_mask >> (half * 32)),
                                      half_instruction_flags, &dest, &x, &y, state)) {
      return error;
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Collect causes before any aliased destination writes. Gfx12 ADD/SUB/SUBREV/MUL
// use the effective DPP destination mask; older MUL policies retain their own masks.
template <rocjitsu::arith::Binary Op, bool Rdna3 = false, bool Gfx1250 = false>
int binary_policy(uint64_t flags, uint32_t exec_mask, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, const uint32_t *const *b, uint32_t *state) {
  using namespace rocjitsu::arith;
  if constexpr (Rdna3 && Op == Binary::Mul) {
    if (mode & RJ_INTERNAL_ARITH_ALU_SDWA) {
      return with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
          flags, exec_mask, mode, d, [&](uint64_t core_mode) {
            return binary_policy<Op, Rdna3>(flags, exec_mask, core_mode, d, a, b, state);
          });
    }
  }
  // These gfx1250 operations have no qualified exact or FP-status model.
  if constexpr (Gfx1250) {
    if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==
        RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
    }
    if (reports_fp_status(flags)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  constexpr bool reports_add_gfx12 =
      !Rdna3 && !Gfx1250 && (Op == Binary::Add || Op == Binary::Sub || Op == Binary::Subrev);
  constexpr bool reports_arithmetic_gfx12 =
      reports_add_gfx12 || (!Rdna3 && !Gfx1250 && Op == Binary::Mul);
  if (reports_arithmetic_gfx12 && rocjitsu::arith::missing_fp_status(flags, exec_mask, state)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error = validate_semantics(flags)) {
    return error;
  }
  if constexpr (Op != Binary::Mul && !reports_add_gfx12) {
    if (reports_fp_status(flags)) {
      return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
    }
  }
  if constexpr (!reports_arithmetic_gfx12) {
    return binary<Op, Rdna3>(flags, exec_mask, mode, d, a, b, state);
  }
  const uint64_t numeric_flags = without_fp_status(flags);
  if (!reports_fp_status(flags) || !exec_mask) {
    return binary<Op, Rdna3>(numeric_flags, exec_mask, mode, d, a, b, state);
  }
  if (int error = binary<Op, Rdna3>(numeric_flags, 0, mode, nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t permuted[32];
  const uint32_t *source = a[0];
  uint32_t write_mask = exec_mask;
  if (mode >> 32) {
    if (mode & RJ_INTERNAL_ARITH_DPP8) {
      dpp8_source(numeric_flags, exec_mask, mode, permuted, source);
    } else {
      write_mask &= dpp16_source(numeric_flags, exec_mask, mode, permuted, source);
    }
    source = permuted;
  }
  uint32_t causes = 0;
  for (uint32_t lanes = write_mask; lanes; lanes &= lanes - 1) {
    const int lane = __builtin_ctz(lanes);
    if constexpr (Op == Binary::Mul) {
      causes |= mul_exceptions_f32(source[lane], b[0][lane], numeric_flags, uint32_t(mode));
    } else if constexpr (reports_add_gfx12) {
      causes |= add_exceptions_f32<Op>(source[lane], b[0][lane], numeric_flags, uint32_t(mode));
    }
  }
  int error = binary<Op, Rdna3>(numeric_flags, write_mask, uint32_t(mode), d, &source, b);
  if (!error) {
    *state |= causes;
  }
  return error;
}

// Validate a whole Wave64 before execution and commit its accumulated causes last.
template <rocjitsu::arith::Binary Op, bool Rdna3 = false, bool Gfx1250 = false>
int binary_policy_wave64(uint64_t flags, uint64_t exec_mask, uint64_t mode, uint32_t *const *d,
                         const uint32_t *const *a, const uint32_t *const *b, uint32_t *state) {
  if (!Rdna3 && !Gfx1250 && rocjitsu::arith::missing_fp_status(flags, exec_mask, state)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (int error =
          binary_policy<Op, Rdna3, Gfx1250>(flags, 0, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  if (!exec_mask) {
    return RJ_INTERNAL_ARITH_SUCCESS;
  }
  uint32_t causes = 0;
  for (int half = 0; half < 2; ++half) {
    uint32_t *dest = d[0] + half * 32;
    const uint32_t *x = a[0] + half * 32, *y = b[0] + half * 32;
    if (int error = binary_policy<Op, Rdna3, Gfx1250>(
            flags, uint32_t(exec_mask >> (half * 32)),
            rocjitsu::arith::dpp_half_wave_instruction_flags(mode, half), &dest, &x, &y, &causes)) {
      return error;
    }
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    *state |= causes;
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Apply a routed FP32 operation to one or two 32-lane halves. Movement is
// row-local and each half snapshots A before an aliased destination changes.
template <typename Mask, typename Half>
int routed_binary(uint64_t flags, Mask exec, uint64_t mode, uint32_t *const *d,
                  const uint32_t *const *a, const uint32_t *const *b, uint32_t *state, Half half) {
  using namespace rocjitsu::arith;
  if (!valid_dpp(mode) || (mode & RJ_INTERNAL_ARITH_ALU_SDWA)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (const int error = half(flags, 0, uint32_t(mode), nullptr, nullptr, nullptr, state)) {
    return error;
  }
  for (unsigned part = 0; part < sizeof(Mask) / sizeof(uint32_t); ++part) {
    uint32_t lanes = uint32_t(uint64_t(exec) >> (32 * part));
    if (!lanes) {
      continue;
    }
    const uint64_t controls = dpp_half_wave_instruction_flags(mode, part);
    if ((controls & RJ_INTERNAL_ARITH_DPP16) && (!(controls & RJ_INTERNAL_ARITH_DPP_ROW_MASK) ||
                                                 !(controls & RJ_INTERNAL_ARITH_DPP_BANK_MASK))) {
      continue;
    }
    const uint32_t *source = a[0] + 32 * part;
    uint32_t routed[32];
    if (controls & RJ_INTERNAL_ARITH_DPP8) {
      dpp8_source(flags, lanes, controls, routed, source);
    } else {
      lanes = dpp16_source(flags, lanes, controls, routed, source);
    }
    if (lanes) {
      uint32_t *dest = d[0] + 32 * part;
      const uint32_t *x = routed, *y = b[0] + 32 * part;
      if (const int error = half(flags, lanes, uint32_t(mode), &dest, &x, &y, state)) {
        return error;
      }
    }
  }
  return RJ_INTERNAL_ARITH_SUCCESS;
}

// Ordinary VOP binary arithmetic on GFX10/11, including the gfx1100 VALU proxy.
template <rocjitsu::arith::Binary Op, typename Mask, typename Numeric, typename Wave32>
int rdna_binary(uint64_t flags, Mask exec_mask, uint64_t mode, uint32_t *const *d,
                const uint32_t *const *a, const uint32_t *const *b, uint32_t *state,
                Numeric numeric, Wave32 wave32) {
  using namespace rocjitsu::arith;
  if (rocjitsu::arith::missing_fp_status(flags, exec_mask, state)) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if (mode >> 32) {
    return routed_binary(flags, exec_mask, mode, d, a, b, state, wave32);
  }
  // GFX10 SDWA source and destination selects belong to register access.
  // Retain its encoded numeric and status controls on the qualified arithmetic.
  mode &= ~uint64_t(RJ_INTERNAL_ARITH_ALU_SDWA);
  if (int error = validate_semantics(flags)) {
    return error;
  }
  const uint64_t numeric_flags = without_fp_status(flags);
  // Encoded OMOD suppresses every cause even when MODE disables numeric scaling.
  if (!reports_fp_status(flags) || !exec_mask || !(flags & RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF) ||
      (mode & (RJ_INTERNAL_ARITH_ALU_CLAMP | RJ_INTERNAL_ARITH_ALU_OMOD_MASK))) {
    return numeric(numeric_flags, exec_mask, mode, d, a, b, nullptr);
  }
  if (int error = numeric(numeric_flags, 0, mode, nullptr, nullptr, nullptr, nullptr)) {
    return error;
  }
  uint32_t raised = 0;
  for (Mask lanes = exec_mask; lanes; lanes &= lanes - 1) {
    const int lane = __builtin_ctzll(lanes);
    if constexpr (Op == Binary::Mul) {
      raised |= mul_exceptions_f32(a[0][lane], b[0][lane], flags, uint32_t(mode));
    } else {
      raised |= add_exceptions_f32<Op>(a[0][lane], b[0][lane], flags, uint32_t(mode));
    }
  }
  // Sources may alias D. Collect causes first and publish after numeric success.
  const int error = numeric(numeric_flags, exec_mask, mode, d, a, b, nullptr);
  if (!error) {
    *state |= raised;
  }
  return error;
}

} // namespace

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, core_mode, d, a, b);
      });
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_add_f32_w32,
                                                   rj_internal_arith_v_add_f32_w32_gfx10);
}

int rj_internal_arith_v_add_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                     excp_flag_user);
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::Sub, true>(flags, exec_mask, core_mode, d, a, b);
      });
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Sub>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_sub_f32_w32,
                                                   rj_internal_arith_v_sub_f32_w32_gfx10);
}

int rj_internal_arith_v_sub_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Sub>(flags, exec_mask, instruction_flags, d, a, b,
                                                     excp_flag_user);
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::Subrev, true>(flags, exec_mask, core_mode, d, a, b);
      });
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Subrev>(flags, exec_mask, instruction_flags, d, a, b,
                                                      trapsts, rj_internal_arith_v_subrev_f32_w32,
                                                      rj_internal_arith_v_subrev_f32_w32_gfx10);
}

int rj_internal_arith_v_subrev_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Subrev>(flags, exec_mask, instruction_flags, d, a,
                                                        b, excp_flag_user);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return binary_policy<rocjitsu::arith::Binary::Mul, true>(flags, exec_mask, instruction_flags, d,
                                                           a, b, trapsts);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_mul_f32_w32,
                                                   rj_internal_arith_v_mul_f32_w32_gfx10);
}

int rj_internal_arith_v_mul_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                     excp_flag_user);
}

// Select the minimum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_num_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags, d, a,
                                                        b, excp_flag_user);
}

int rj_internal_arith_v_min_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_min_num_f32_w32_numeric);
}

// Select the maximum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_num_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags, d, a,
                                                        b, excp_flag_user);
}

int rj_internal_arith_v_max_num_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_max_num_f32_w32_numeric);
}

// Select the NaN-propagating minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_minimum_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags, d, a,
                                                         b, excp_flag_user);
}

int rj_internal_arith_v_minimum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_minimum_f32_w32_numeric);
}

// Select the NaN-propagating maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_maximum_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags, d, a,
                                                         b, excp_flag_user);
}

int rj_internal_arith_v_maximum_f32_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_maximum_f32_w32_numeric);
}

// Multiply the operands with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_dx9_zero_f32_w32(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  using namespace rocjitsu::arith;
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) <=
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return binary<Binary::MulDx9Zero, true>(flags, exec_mask, instruction_flags, d, a, b, nullptr);
  }
  return dx9_mul<FpArch::PreGfx12, binary<Binary::MulDx9Zero, true>>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Multiply the operands with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_dx9_zero_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  using namespace rocjitsu::arith;
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) <=
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return binary<Binary::MulDx9Zero, false>(flags, exec_mask, instruction_flags, d, a, b, nullptr);
  }
  return dx9_mul<FpArch::Gfx12, binary<Binary::MulDx9Zero, false>>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Select the minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::MinLegacy, true>(flags, exec_mask, core_mode, d, a,
                                                                b);
      });
}

int rj_internal_arith_v_min_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<32, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_min_f32_w32_numeric);
}

// Select the maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_f32_w32_numeric(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::MaxLegacy, true>(flags, exec_mask, core_mode, d, a,
                                                                b);
      });
}

int rj_internal_arith_v_max_f32_w32(uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<32, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_max_f32_w32_numeric);
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::Add, true>(flags, exec_mask, core_mode, d, a,
                                                                 b);
      });
}

// Add the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_add_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Add>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_add_f32_w64,
                                                   rj_internal_arith_v_add_f32_w32_gfx10);
}

int rj_internal_arith_v_add_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Add>(flags, exec_mask, instruction_flags, d,
                                                            a, b, excp_flag_user);
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::Sub, true>(flags, exec_mask, core_mode, d, a,
                                                                 b);
      });
}

// Subtract B from A for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_sub_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Sub>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_sub_f32_w64,
                                                   rj_internal_arith_v_sub_f32_w32_gfx10);
}

int rj_internal_arith_v_sub_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Sub>(flags, exec_mask, instruction_flags, d,
                                                            a, b, excp_flag_user);
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *const *d,
                                       const uint32_t *const *a, const uint32_t *const *b,
                                       [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::Subrev, true>(flags, exec_mask, core_mode, d,
                                                                    a, b);
      });
}

// Subtract A from B for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_subrev_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Subrev>(flags, exec_mask, instruction_flags, d, a, b,
                                                      trapsts, rj_internal_arith_v_subrev_f32_w64,
                                                      rj_internal_arith_v_subrev_f32_w32_gfx10);
}

int rj_internal_arith_v_subrev_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Subrev>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Mul, true>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Multiply the operands for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *trapsts) {
  return rdna_binary<rocjitsu::arith::Binary::Mul>(flags, exec_mask, instruction_flags, d, a, b,
                                                   trapsts, rj_internal_arith_v_mul_f32_w64,
                                                   rj_internal_arith_v_mul_f32_w32_gfx10);
}

int rj_internal_arith_v_mul_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Mul>(flags, exec_mask, instruction_flags, d,
                                                            a, b, excp_flag_user);
}

// Select the minimum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_num_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

int rj_internal_arith_v_min_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_min_num_f32_w64_numeric);
}

// Select the maximum with numeric-preferred NaN selection for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_num_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags,
                                                               d, a, b, excp_flag_user);
}

int rj_internal_arith_v_max_num_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_max_num_f32_w64_numeric);
}

// Select the NaN-propagating minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_minimum_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

int rj_internal_arith_v_minimum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_minimum_f32_w64_numeric);
}

// Select the NaN-propagating maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_maximum_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const uint32_t *const *a, const uint32_t *const *b,
                                              uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags,
                                                                d, a, b, excp_flag_user);
}

int rj_internal_arith_v_maximum_f32_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const uint32_t *const *a, const uint32_t *const *b,
                                        uint32_t *excp_flag_user) {
  return rocjitsu::arith::rdna_binary_selection<32, false, true, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user,
      rj_arith_v_maximum_f32_w64_numeric);
}

// Multiply the operands with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_dx9_zero_f32_w64(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *const *d,
                                             const uint32_t *const *a, const uint32_t *const *b,
                                             uint32_t *trapsts) {
  using namespace rocjitsu::arith;
  if (instruction_flags & RJ_INTERNAL_ARITH_ALU_SDWA) {
    return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;
  }
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) <=
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return binary_wave64<Binary::MulDx9Zero, true>(flags, exec_mask, instruction_flags, d, a, b,
                                                   nullptr);
  }
  return dx9_mul<FpArch::PreGfx12, binary_wave64<Binary::MulDx9Zero, true>>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts);
}

// Multiply the operands with DX9 zero-product rules for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
int rj_internal_arith_v_mul_dx9_zero_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *const *d,
                                                   const uint32_t *const *a,
                                                   const uint32_t *const *b,
                                                   uint32_t *excp_flag_user) {
  using namespace rocjitsu::arith;
  if ((flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) <=
      RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {
    return binary_wave64<Binary::MulDx9Zero, false>(flags, exec_mask, instruction_flags, d, a, b,
                                                    nullptr);
  }
  return dx9_mul<FpArch::Gfx12, binary_wave64<Binary::MulDx9Zero, false>>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Select the minimum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_min_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::MinLegacy, true>(flags, exec_mask, core_mode,
                                                                       d, a, b);
      });
}

int rj_internal_arith_v_min_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<32, true, false, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_min_f32_w64_numeric);
}

// Select the maximum for selected lanes.
// Return errors before changing outputs. FP status is accumulated only when resolved semantics
// require it.
static int rj_arith_v_max_f32_w64_numeric(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *const *d,
                                          const uint32_t *const *a, const uint32_t *const *b,
                                          [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::MaxLegacy, true>(flags, exec_mask, core_mode,
                                                                       d, a, b);
      });
}

int rj_internal_arith_v_max_f32_w64(uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags,
                                    uint32_t *const *d, const uint32_t *const *a,
                                    const uint32_t *const *b, uint32_t *trapsts) {
  return rocjitsu::arith::rdna_binary_selection<32, true, true, false>(
      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_max_f32_w64_numeric);
}

// Inherited CDNA legacy selection: prefer B for two NaNs; IEEE signaling priority is A then
// B. Only gfx908 and gfx90a (until its reroute lands) still call it, though MI100 and MI210
// return A; gfx942 and gfx950 call the unsuffixed entries, which prefer A as hardware does.
int rj_internal_arith_v_min_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::MinLegacyCdna, true>(flags, exec_mask, core_mode, d,
                                                                    a, b);
      });
}

// Inherited CDNA legacy selection: prefer B for two NaNs; IEEE signaling priority is A then
// B. Only gfx908 and gfx90a (until its reroute lands) still call it, though MI100 and MI210
// return A; gfx942 and gfx950 call the unsuffixed entries, which prefer A as hardware does.
int rj_internal_arith_v_min_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::MinLegacyCdna, true>(flags, exec_mask,
                                                                           core_mode, d, a, b);
      });
}

// Inherited CDNA legacy selection: prefer B for two NaNs; IEEE signaling priority is A then
// B. Only gfx908 and gfx90a (until its reroute lands) still call it, though MI100 and MI210
// return A; gfx942 and gfx950 call the unsuffixed entries, which prefer A as hardware does.
int rj_internal_arith_v_max_f32_w32_gfx942(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary<rocjitsu::arith::Binary::MaxLegacyCdna, true>(flags, exec_mask, core_mode, d,
                                                                    a, b);
      });
}

// Inherited CDNA legacy selection: prefer B for two NaNs; IEEE signaling priority is A then
// B. Only gfx908 and gfx90a (until its reroute lands) still call it, though MI100 and MI210
// return A; gfx942 and gfx950 call the unsuffixed entries, which prefer A as hardware does.
int rj_internal_arith_v_max_f32_w64_gfx942(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *const *d,
                                           const uint32_t *const *a, const uint32_t *const *b,
                                           [[maybe_unused]] uint32_t *trapsts) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::F32Mode>(
      flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) {
        return binary_wave64<rocjitsu::arith::Binary::MaxLegacyCdna, true>(flags, exec_mask,
                                                                           core_mode, d, a, b);
      });
}

int rj_internal_arith_v_min_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_min_num_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary_wave64<rocjitsu::arith::Binary::MinNum>(flags, exec_mask, instruction_flags, d, a,
                                                        b);
}

int rj_internal_arith_v_max_num_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_max_num_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary_wave64<rocjitsu::arith::Binary::MaxNum>(flags, exec_mask, instruction_flags, d, a,
                                                        b);
}

int rj_internal_arith_v_minimum_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_minimum_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary_wave64<rocjitsu::arith::Binary::Minimum>(flags, exec_mask, instruction_flags, d, a,
                                                         b);
}

int rj_internal_arith_v_maximum_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags, d, a, b);
}

int rj_internal_arith_v_maximum_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *const *d,
                                                const uint32_t *const *a, const uint32_t *const *b,
                                                [[maybe_unused]] uint32_t *excp_flag_user) {
  if (int error = rocjitsu::arith::validate_semantics(flags)) {
    return error;
  }
  if (rocjitsu::arith::reports_fp_status(flags)) {
    return RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS;
  }
  return binary_wave64<rocjitsu::arith::Binary::Maximum>(flags, exec_mask, instruction_flags, d, a,
                                                         b);
}

// Carry gfx1250 ADD numerics and inherited status without strict qualification.
int rj_internal_arith_v_add_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Add, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 ADD numerics and inherited status without strict qualification.
int rj_internal_arith_v_add_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Add, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 SUB numerics and inherited status without strict qualification.
int rj_internal_arith_v_sub_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Sub, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 SUB numerics and inherited status without strict qualification.
int rj_internal_arith_v_sub_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Sub, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 SUBREV numerics and inherited status without strict qualification.
int rj_internal_arith_v_subrev_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Subrev, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 SUBREV numerics and inherited status without strict qualification.
int rj_internal_arith_v_subrev_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *const *d,
                                               const uint32_t *const *a, const uint32_t *const *b,
                                               uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Subrev, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 MUL numerics and inherited status without strict qualification.
int rj_internal_arith_v_mul_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy<rocjitsu::arith::Binary::Mul, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}

// Carry gfx1250 MUL numerics and inherited status without strict qualification.
int rj_internal_arith_v_mul_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                            uint64_t instruction_flags, uint32_t *const *d,
                                            const uint32_t *const *a, const uint32_t *const *b,
                                            uint32_t *excp_flag_user) {
  return binary_policy_wave64<rocjitsu::arith::Binary::Mul, false, true>(
      flags, exec_mask, instruction_flags, d, a, b, excp_flag_user);
}
