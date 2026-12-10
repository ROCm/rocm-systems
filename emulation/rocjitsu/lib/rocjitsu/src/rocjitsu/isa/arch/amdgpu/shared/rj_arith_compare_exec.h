// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_compare.h"
#include "rocjitsu/isa/arch/amdgpu/shared/fp_format.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <bit>
#include <cstdint>

namespace rocjitsu::amdgpu::arith {
using Compare32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *const *,
                                  const uint32_t *const *);
using Compare64Function = int (*)(uint64_t, uint64_t, uint64_t, uint64_t *, const uint32_t *const *,
                                  const uint32_t *const *);

// Keep observed source views alive through the call. Constant predicates and
// empty EXEC do not observe inputs; rj-arith still validates flags in those cases.
template <unsigned Bits, unsigned SecondBits = Bits, typename Invoke>
inline int with_compare_inputs(Wavefront &wave, uint64_t exec_mask, const Operand &source_a,
                               const Operand &source_b, bool constant, uint64_t modifiers,
                               Invoke invoke) {
  static_assert(SecondBits == Bits || SecondBits == 32);
  if (constant || !exec_mask) {
    return invoke(nullptr, nullptr);
  }
  RegisterAccess registers(wave);
  if constexpr (Bits == 64) {
    VectorInput64 a(registers, wave, source_a, exec_mask);
    if constexpr (SecondBits == 64) {
      VectorInput64 b(registers, wave, source_b, exec_mask);
      return invoke(a.data.data(), b.data.data());
    } else {
      VectorInput32 b(registers, wave, source_b, exec_mask);
      return invoke(a.data.data(), &b.data);
    }
  } else {
    VectorInput32 a(registers, wave, source_a, exec_mask,
                    Bits == 16 ? (modifiers & RJ_ARITH_ALU_HIGH_A ? 0xC : 0x3) : 0xF);
    VectorInput32 b(registers, wave, source_b, exec_mask,
                    SecondBits == 16 ? (modifiers & RJ_ARITH_ALU_HIGH_B ? 0xC : 0x3) : 0xF);
    return invoke(&a.data, &b.data);
  }
}

// Commit receives a wave-sized mask only after successful source access and arithmetic.
// Empty EXEC
// still produces a zero mask; constant predicates never observe source registers.
// CLASS predicates use a one-word class mask even when A spans two VGPRs.
template <unsigned Bits, unsigned SecondBits = Bits, typename Commit>
inline void execute_compare(Wavefront &wave, Compare32Function wave32, Compare64Function wave64,
                            uint64_t flags, uint64_t modifiers, const Operand &source_a,
                            const Operand &source_b, bool constant, Commit commit) {
  const uint64_t exec_mask = wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  uint64_t result = 0;
  auto invoke = [&](const uint32_t *const *a, const uint32_t *const *b) {
    if (wave.wf_size() == 64) {
      return wave64(flags, exec_mask, modifiers, &result, a, b);
    }
    uint32_t result32 = 0;
    const int status = wave32(flags, uint32_t(exec_mask), modifiers, &result32, a, b);
    result = result32;
    return status;
  };
  const int status = with_compare_inputs<Bits, SecondBits>(wave, exec_mask, source_a, source_b,
                                                           constant, modifiers, invoke);
  if (wave.instruction_execution_failed()) {
    return;
  }
  if (status != RJ_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  commit(result);
}

template <typename Commit>
inline void execute_routed_class(Wavefront &wave, Compare32Function wave32,
                                 Compare64Function wave64, uint64_t mode, const Operand &source,
                                 const Operand &classes, uint64_t read_a, uint64_t read_b,
                                 uint8_t bytes_a, uint8_t bytes_b, Commit commit) {
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, read_a, bytes_a);
  VectorInput32 b(registers, wave, classes, read_b, bytes_b);
  if (wave.instruction_execution_failed()) {
    return;
  }
  const uint64_t flags = wave.cu().arithmetic_flags();
  uint32_t lo = 0;
  uint64_t mask = 0;
  const int rc = wave.wf_size() == 32
                     ? wave32(flags, uint32_t(wave.exec()), mode, &lo, &a.data, &b.data)
                     : wave64(flags, wave.exec(), mode, &mask, &a.data, &b.data);
  if (rc != RJ_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  commit(wave.wf_size() == 32 ? lo : mask);
}

// A CLASS DPP filters the predicate itself. Both VCC/SDST and CMPX receive a
// full result mask, including zero bits for suppressed rows and inactive lanes.
template <unsigned Bits, typename Inst, typename Commit>
inline void execute_dpp_class(const Inst &inst, Wavefront &wave, Compare32Function wave32,
                              Compare64Function wave64, const Operand &source,
                              const Operand &classes, Commit commit) {
  const auto route = decode_native_dpp(inst, wave);
  uint64_t mode = route.descriptor;
  if constexpr (requires { inst.inst_.abs; }) {
    mode |= uint64_t(inst.inst_.abs & 1u) * RJ_ARITH_ALU_ABS_A |
            uint64_t(inst.inst_.neg & 1u) * RJ_ARITH_ALU_NEG_A |
            (inst.inst_.clamp ? RJ_ARITH_ALU_CLAMP : 0u);
    if constexpr (Bits == 16) {
      mode |= uint64_t(vop3_opsel(inst.inst_) & 3u) * RJ_ARITH_ALU_HIGH_A;
    }
  } else {
    mode |= uint64_t(inst.dpp_modifiers_.absolute & 1u) * RJ_ARITH_ALU_ABS_A |
            uint64_t(inst.dpp_modifiers_.negate & 1u) * RJ_ARITH_ALU_NEG_A;
  }
  execute_routed_class(wave, wave32, wave64, mode, source, classes, route.source_mask,
                       route.write_mask,
                       Bits == 32                     ? 15
                       : (mode & RJ_ARITH_ALU_HIGH_A) ? 12
                                                      : 3,
                       Bits == 32                     ? 15
                       : (mode & RJ_ARITH_ALU_HIGH_B) ? 12
                                                      : 3,
                       commit);
}

template <unsigned Bits, typename Inst, typename Commit>
inline void execute_sdwa_class(const Inst &inst, Wavefront &wave, Compare32Function wave32,
                               Compare64Function wave64, const Operand &source,
                               const Operand &classes, Commit commit) {
  const uint64_t mode = uint64_t(inst.sdwa_src0_sel_) << RJ_ARITH_CMP_SDWA_SEL_A_SHIFT |
                        uint64_t(inst.sdwa_src1_sel_) << RJ_ARITH_CMP_SDWA_SEL_B_SHIFT |
                        (inst.sdwa_src0_sext_ ? RJ_ARITH_CMP_SDWA_SEXT_A : 0u) |
                        (inst.sdwa_src1_sext_ ? RJ_ARITH_CMP_SDWA_SEXT_B : 0u) |
                        (inst.sdwa_src0_abs_ ? RJ_ARITH_ALU_ABS_A : 0u) |
                        (inst.sdwa_src0_neg_ ? RJ_ARITH_ALU_NEG_A : 0u);
  auto bytes = [](uint32_t selection, bool absolute, bool negate) {
    if constexpr (Bits == 16) {
      selection = sdwa::half_compare_read_selection(selection, absolute, negate);
    }
    return sdwa::sdwa_src_byte_mask(selection);
  };
  execute_routed_class(wave, wave32, wave64, mode, source, classes, wave.exec(), wave.exec(),
                       bytes(inst.sdwa_src0_sel_, inst.sdwa_src0_abs_, inst.sdwa_src0_neg_),
                       bytes(inst.sdwa_src1_sel_, false, false), commit);
}

using FloatCompare32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *,
                                       const uint32_t *const *, const uint32_t *const *,
                                       uint32_t *);
using FloatCompare64Function = int (*)(uint64_t, uint64_t, uint64_t, uint64_t *,
                                       const uint32_t *const *, const uint32_t *const *,
                                       uint32_t *);

// Gfx950 constant predicates (F/TRU) read operands when reporting TRAPSTS with DX10_CLAMP == 0.
inline bool gfx950_constant_compare_reads_inputs(uint64_t flags, bool dx10_clamp) {
  const uint64_t semantics = flags & RJ_ARITH_SEMANTICS_MASK;
  return !dx10_clamp && semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS;
}

// Report fresh causes separately from sticky state so repeated exceptions still
// reach trap delivery. A rejected call commits neither its mask nor its causes.
// Gfx12 observes full EXEC for its signaling policy; older targets may limit
// source reads to the lanes admitted by DPP.
template <unsigned Bits, bool Gfx10Signaling = false, typename Commit>
inline void execute_float_compare(Wavefront &wave, FloatCompare32Function wave32,
                                  FloatCompare64Function wave64, uint64_t flags, uint64_t modifiers,
                                  const Operand &source_a, const Operand &source_b, bool constant,
                                  Commit commit, uint64_t exec_mask = ~0ULL,
                                  bool observe_full_exec = true) {
  const uint32_t denorm = Bits == 32 ? wave.fp_denorm_mode_f32() : wave.fp_denorm_mode_f16_f64();
  if (!(denorm & 1)) {
    flags |= RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (wave.ieee_mode()) {
    flags |= RJ_ARITH_FP_IEEE_MODE;
  }
  exec_mask &= wave.exec() & (wave.wf_size() == 32 ? 0xffffffffULL : ~0ULL);
  uint64_t result = 0;
  uint32_t causes = 0;
  auto invoke = [&](const uint32_t *const *a, const uint32_t *const *b) {
    uint32_t *state = &causes;
    // Arithmetic/status policy stays in the selected library entry point.
    if (wave.wf_size() == 64) {
      return wave64(flags, exec_mask, modifiers, &result, a, b, state);
    }
    uint32_t result32 = 0;
    const int status = wave32(flags, uint32_t(exec_mask), modifiers, &result32, a, b, state);
    result = result32;
    return status;
  };
  const bool skip_inputs = constant && !(Gfx10Signaling && (modifiers & RJ_ARITH_ALU_CLAMP));
  const uint64_t input_exec_mask = Gfx10Signaling || !observe_full_exec ? exec_mask : wave.exec();
  const int status = with_compare_inputs<Bits>(wave, input_exec_mask, source_a, source_b,
                                               skip_inputs, modifiers, invoke);
  if (wave.instruction_execution_failed()) {
    return;
  }
  if (status != RJ_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  commit(result);
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Execute a Wave64-only predicate. Unsupported test-CU wave sizes fail before
// source observation or mask/status commits; ordinary Wave32 bridges are unaffected.
template <unsigned Bits, typename Commit>
inline void execute_float_compare_wave64(Wavefront &wave, FloatCompare64Function function,
                                         uint64_t flags, uint64_t modifiers,
                                         const Operand &source_a, const Operand &source_b,
                                         bool constant, Commit commit, uint64_t exec_mask) {
  if (wave.wf_size() != 64) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  execute_float_compare<Bits>(wave, nullptr, function, flags, modifiers, source_a, source_b,
                              constant, commit, exec_mask);
}
} // namespace rocjitsu::amdgpu::arith
