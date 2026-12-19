// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 and FP64 exception causes for waves that enable ALU traps, whatever the arithmetic
// semantics.
//
// Only bit_exact_strict_with_fp_status reports causes, and the CDNA entry points reject it. A
// wave with a trap enabled instead asks the RDNA4 entry point of the same operation, whose
// causes are fitted to gfx1201 captures, and keeps the result of the configured semantics. The
// answer is best effort: it follows RDNA4 rules, so INEXACT, UNDERFLOW and INPUT_DENORM can
// differ from the executing ISA, and operations without a row below report nothing.
//
// Not modelled, because the RDNA4 entry reports no status or has other semantics: MAD, MAC,
// FMA_DX9_ZERO, MULLIT, TRIG_PREOP, EXP/LOG_LEGACY, TANH, the CDNA legacy MIN/MAX/MED3 family,
// FMAC_F64 and the literal FMAAK/FMAMK forms. FP16, packed, conversion and compare
// instructions are not routed through the hooked helpers. Scalar FP, dual-issue VOPD and the
// pseudo-scalar V_S_* forms carry operations of their own, which have no row.

#pragma once

#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_exceptions.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <cstdint>
#include <type_traits>

namespace rocjitsu::amdgpu::arith {

// One row per modelled operation: the Operation, the stem of its RDNA4 entry points
// (rj_internal_arith_v_<stem>_w32<suffix> and _w64<suffix>), that entry's suffix, the width of
// its source lanes, and its rounding. The FP32 min/max family is RDNA4 native and has no suffix. A
// helper only consults rows of its own width, because FP64 entries read a lo/hi pointer pair per
// source. RDNA4 runs the FP32 transcendentals and exponent extraction in round-to-nearest-even
// whatever MODE says (fixed), and some of those entries reject any other mode; every other row
// follows MODE (guest).
#define RJ_ALU_MODEL_UNARY(X)                                                                      \
  X(V_SQRT_F32, sqrt_f32, _gfx12, 32, fixed)                                                       \
  X(V_RCP_F32, rcp_f32, _gfx12, 32, fixed)                                                         \
  X(V_RSQ_F32, rsq_f32, _gfx12, 32, fixed)                                                         \
  X(V_RCP_IFLAG_F32, rcp_iflag_f32, _gfx12, 32, fixed)                                             \
  X(V_EXP_F32, exp_f32, _gfx12, 32, fixed)                                                         \
  X(V_LOG_F32, log_f32, _gfx12, 32, fixed)                                                         \
  X(V_SIN_F32, sin_f32, _gfx12, 32, fixed)                                                         \
  X(V_COS_F32, cos_f32, _gfx12, 32, fixed)                                                         \
  X(V_FRACT_F32, fract_f32, _gfx12, 32, guest)                                                     \
  X(V_TRUNC_F32, trunc_f32, _gfx12, 32, guest)                                                     \
  X(V_CEIL_F32, ceil_f32, _gfx12, 32, guest)                                                       \
  X(V_FLOOR_F32, floor_f32, _gfx12, 32, guest)                                                     \
  X(V_RNDNE_F32, rndne_f32, _gfx12, 32, guest)                                                     \
  X(V_FREXP_MANT_F32, frexp_mant_f32, _gfx12, 32, guest)                                           \
  X(V_FREXP_EXP_I32_F32, frexp_exp_i32_f32, _gfx12, 32, fixed)                                     \
  X(V_SQRT_F64, sqrt_f64, _gfx12, 64, guest)                                                       \
  X(V_RCP_F64, rcp_f64, _gfx12, 64, guest)                                                         \
  X(V_RSQ_F64, rsq_f64, _gfx12, 64, guest)                                                         \
  X(V_FRACT_F64, fract_f64, _gfx12, 64, guest)                                                     \
  X(V_TRUNC_F64, trunc_f64, _gfx12, 64, guest)                                                     \
  X(V_CEIL_F64, ceil_f64, _gfx12, 64, guest)                                                       \
  X(V_FLOOR_F64, floor_f64, _gfx12, 64, guest)                                                     \
  X(V_RNDNE_F64, rndne_f64, _gfx12, 64, guest)                                                     \
  X(V_FREXP_MANT_F64, frexp_mant_f64, _gfx12, 64, guest)                                           \
  X(V_FREXP_EXP_I32_F64, frexp_exp_i32_f64, _gfx12, 64, fixed)

#define RJ_ALU_MODEL_BINARY(X)                                                                     \
  X(V_ADD_F32, add_f32, _gfx12, 32, guest)                                                         \
  X(V_SUB_F32, sub_f32, _gfx12, 32, guest)                                                         \
  X(V_SUBREV_F32, subrev_f32, _gfx12, 32, guest)                                                   \
  X(V_MUL_F32, mul_f32, _gfx12, 32, guest)                                                         \
  X(V_MUL_DX9_ZERO_F32, mul_dx9_zero_f32, _gfx12, 32, guest)                                       \
  X(V_MUL_LEGACY_F32, mul_dx9_zero_f32, _gfx12, 32, guest)                                         \
  X(V_LDEXP_F32, ldexp_f32, _gfx12, 32, guest)                                                     \
  X(V_MIN_NUM_F32, min_num_f32, , 32, guest)                                                       \
  X(V_MAX_NUM_F32, max_num_f32, , 32, guest)                                                       \
  X(V_MINIMUM_F32, minimum_f32, , 32, guest)                                                       \
  X(V_MAXIMUM_F32, maximum_f32, , 32, guest)                                                       \
  X(V_ADD_F64, add_f64, _gfx12, 64, guest)                                                         \
  X(V_MUL_F64, mul_f64, _gfx12, 64, guest)                                                         \
  X(V_LDEXP_F64, ldexp_f64, _gfx12, 64, guest)                                                     \
  X(V_MIN_NUM_F64, min_num_f64, , 64, guest)                                                       \
  X(V_MAX_NUM_F64, max_num_f64, , 64, guest)                                                       \
  X(V_MINIMUM_F64, minimum_f64, , 64, guest)                                                       \
  X(V_MAXIMUM_F64, maximum_f64, , 64, guest)

// FMAC's accumulator arrives as C, like any other FMA addend.
#define RJ_ALU_MODEL_TERNARY(X)                                                                    \
  X(V_FMA_F32, fma_f32, _gfx12, 32, guest)                                                         \
  X(V_FMAC_F32, fma_f32, _gfx12, 32, guest)                                                        \
  X(V_DIV_FIXUP_F32, div_fixup_f32, _gfx12, 32, guest)                                             \
  X(V_FMA_F64, fma_f64, _gfx12, 64, guest)                                                         \
  X(V_DIV_FIXUP_F64, div_fixup_f64, _gfx12, 64, guest)

namespace detail {

// FP32 operands are lane arrays and FP64 operands lo/hi pairs.
template <unsigned Bits>
using ModelSource = std::conditional_t<Bits == 64, const uint32_t *const *, const uint32_t *>;
template <unsigned Bits>
using ModelOutput = std::conditional_t<Bits == 64, uint32_t *const *, uint32_t *>;

// Scratch output in either form; FREXP_EXP_I32_F64 writes one lane array from a pair source.
class ScratchOutput {
public:
  ScratchOutput() = default;
  ScratchOutput(const ScratchOutput &) = delete;
  ScratchOutput &operator=(const ScratchOutput &) = delete;

  operator uint32_t *() { return words_[0]; }
  operator uint32_t * const *() { return pair_; }

private:
  uint32_t words_[2][64];
  uint32_t *pair_[2] = {words_[0], words_[1]};
};

// Evaluate on scratch output and keep only the causes. The guest's own execution supplies the
// result, so a rejected model never fails the instruction.
template <typename Wave32, typename Wave64, typename... Sources>
inline uint32_t evaluate_causes(Wave32 wave32, Wave64 wave64, bool wave_is_32, uint64_t exec,
                                uint64_t flags, uint64_t modifiers, const Sources &...sources) {
  flags = (flags & ~(RJ_INTERNAL_ARITH_SEMANTICS_MASK | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF)) |
          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
  modifiers &= ~uint64_t{RJ_INTERNAL_ARITH_ALU_SDWA};
  ScratchOutput scratch;
  uint32_t causes = 0;
  const int error = wave_is_32
                        ? wave32(flags, uint32_t(exec), modifiers, scratch, sources..., &causes)
                        : wave64(flags, exec, modifiers, scratch, sources..., &causes);
  return error == RJ_INTERNAL_ARITH_SUCCESS ? causes : 0;
}

// Whether a row's entry reads these sources. LDEXP_F64 takes a pair and an integer lane array, so
// the width alone does not choose between it and the other FP64 binary rows.
template <typename Entry, typename... Sources>
constexpr bool accepts = std::is_invocable_v<Entry, uint64_t, uint32_t, uint64_t, ScratchOutput &,
                                             const Sources &..., uint32_t *>;

// Skip configurations whose own entry point already reports, and operations without a model.
// Before gfx12, DX10_CLAMP suppresses every cause.
inline bool models_causes(const Wavefront &wave, uint64_t flags) {
  return wave.alu_cause_operation() != Operation::Unknown &&
         (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) !=
             RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS &&
         !wave.instruction_execution_failed() &&
         (wave.uses_separate_trap_ctrl() || !wave.dx10_clamp());
}

// SDWA forms pass MODE's rounding through for their output, so fixed rows drop it here.
constexpr uint64_t guest_rounding_flags(uint64_t flags) { return flags; }
constexpr uint64_t fixed_rounding_flags(uint64_t flags) {
  return flags & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
}

#define RJ_ALU_MODEL_CASE(operation, stem, suffix, width, rounding)                                \
  case Operation::operation:                                                                       \
    if constexpr (width == Bits &&                                                                 \
                  accepts<decltype(&rj_internal_arith_v_##stem##_w32##suffix), Sources...>) {      \
      return evaluate_causes(rj_internal_arith_v_##stem##_w32##suffix,                             \
                             rj_internal_arith_v_##stem##_w64##suffix, wave.wf_size() == 32, exec, \
                             rounding##_rounding_flags(flags), modifiers, sources...);             \
    }                                                                                              \
    return 0;

// The number of sources picks the row table; a row of another width, or whose entry reads other
// sources, falls through to zero.
template <unsigned Bits, typename... Sources>
[[gnu::noinline]] inline uint32_t causes_of(const Wavefront &wave, uint64_t exec, uint64_t flags,
                                            uint64_t modifiers, const Sources &...sources) {
  if (!models_causes(wave, flags)) {
    return 0;
  }
  if constexpr (sizeof...(Sources) == 1) {
    switch (wave.alu_cause_operation()) {
      RJ_ALU_MODEL_UNARY(RJ_ALU_MODEL_CASE)
    default:
      return 0;
    }
  } else if constexpr (sizeof...(Sources) == 2) {
    switch (wave.alu_cause_operation()) {
      RJ_ALU_MODEL_BINARY(RJ_ALU_MODEL_CASE)
    default:
      return 0;
    }
  } else {
    switch (wave.alu_cause_operation()) {
      RJ_ALU_MODEL_TERNARY(RJ_ALU_MODEL_CASE)
    default:
      return 0;
    }
  }
}

#undef RJ_ALU_MODEL_CASE

template <unsigned Bits, typename Wave32, typename Wave64>
inline uint32_t fmas_causes(Wave32 wave32, Wave64 wave64, bool wave_is_32, uint64_t exec,
                            uint64_t flags, uint64_t modifiers, ModelSource<Bits> a,
                            ModelSource<Bits> b, ModelSource<Bits> c, uint64_t condition) {
  using Output = ModelOutput<Bits>;
  using Source = ModelSource<Bits>;
  return evaluate_causes(
      [&](uint64_t f, uint32_t lanes, uint64_t m, Output d, Source x, Source y, Source z,
          uint32_t *status) {
        return wave32(f, lanes, m, d, x, y, z, uint32_t(condition), status);
      },
      [&](uint64_t f, uint64_t lanes, uint64_t m, Output d, Source x, Source y, Source z,
          uint32_t *status) { return wave64(f, lanes, m, d, x, y, z, condition, status); },
      wave_is_32, exec, flags, modifiers, a, b, c);
}

// FMAS also consumes the per-lane scale decision.
template <unsigned Bits>
[[gnu::noinline]] inline uint32_t
div_fmas_causes(const Wavefront &wave, uint64_t exec, uint64_t flags, uint64_t modifiers,
                ModelSource<Bits> a, ModelSource<Bits> b, ModelSource<Bits> c, uint64_t condition) {
  if (!models_causes(wave, flags)) {
    return 0;
  }
  const Operation operation = wave.alu_cause_operation();
  if constexpr (Bits == 32) {
    if (operation == Operation::V_DIV_FMAS_F32) {
      return fmas_causes<Bits>(rj_internal_arith_v_div_fmas_f32_w32_gfx12,
                               rj_internal_arith_v_div_fmas_f32_w64_gfx12, wave.wf_size() == 32,
                               exec, flags, modifiers, a, b, c, condition);
    }
  } else {
    if (operation == Operation::V_DIV_FMAS_F64) {
      return fmas_causes<Bits>(rj_internal_arith_v_div_fmas_f64_w32_gfx12,
                               rj_internal_arith_v_div_fmas_f64_w64_gfx12, wave.wf_size() == 32,
                               exec, flags, modifiers, a, b, c, condition);
    }
  }
  return 0;
}

} // namespace detail

#undef RJ_ALU_MODEL_UNARY
#undef RJ_ALU_MODEL_BINARY
#undef RJ_ALU_MODEL_TERNARY

// The entry points below are called for every instruction of the modelled families, so a wave
// without an enabled ALU trap leaves after one cheap check. @p exec is the lane mask the
// instruction's own entry point receives, and the sources are the pointers it reads, before its
// result can overwrite an aliased source: lane arrays for FP32 and lo/hi pairs for FP64. Bits
// selects which rows may consult them.

/// @brief Modelled causes of the wave's current unary, binary or ternary instruction, chosen by
/// the number of sources, on @p Bits-wide sources.
template <unsigned Bits, typename... Sources>
inline uint32_t model_alu_causes(const Wavefront &wave, uint64_t exec, uint64_t flags,
                                 uint64_t modifiers, const Sources &...sources) {
  static_assert(sizeof...(Sources) >= 1 && sizeof...(Sources) <= 3);
  if (alu_exception_traps_enabled(wave)) [[unlikely]] {
    return detail::causes_of<Bits>(wave, exec, flags, modifiers, sources...);
  }
  return 0;
}

/// @brief Modelled causes of the wave's current DIV_FMAS on @p Bits-wide sources, whose scale
/// decision is @p condition.
template <unsigned Bits>
inline uint32_t model_alu_div_fmas_causes(const Wavefront &wave, uint64_t exec, uint64_t flags,
                                          uint64_t modifiers, detail::ModelSource<Bits> a,
                                          detail::ModelSource<Bits> b, detail::ModelSource<Bits> c,
                                          uint64_t condition) {
  if (alu_exception_traps_enabled(wave)) [[unlikely]] {
    return detail::div_fmas_causes<Bits>(wave, exec, flags, modifiers, a, b, c, condition);
  }
  return 0;
}

} // namespace rocjitsu::amdgpu::arith
