// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CDNA and older Radeon unary arithmetic with staged SDWA output.
// CDNA half results additionally retain their true16 publication policy.
// The library owns arithmetic; operand observations and destination placement stay here.

#pragma once

#include "rj_arith/rj_arith.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_float_exec.h"

#include <cstdint>

namespace rocjitsu::amdgpu::arith {
// Evaluate the whole wave before aliased stores. The library owns SDWA output controls;
// old CDNA low-half results zero-extend, while high halves preserve low bits.
template <bool Half, bool OldCdna, typename Inst>
inline void execute_cdna_integral_unary(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                        FloatUnary64Function wave64, uint64_t flags,
                                        uint64_t modifiers, const Operand &destination,
                                        const Operand &source) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = Half ? float16_flags(wave, flags, OldCdna) : float32_flags(wave, flags, OldCdna);
  RegisterAccess registers(wave);
  VectorInput32 input(registers, wave, source, wave.exec(),
                      Half ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3) : 0xF);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t causes = 0;
  const auto invoke = [&](uint32_t *d, uint64_t mask) {
    return wave.wf_size() == 32 ? wave32(flags, uint32_t(mask), modifiers, d, input.data, &causes)
                                : wave64(flags, mask, modifiers, d, input.data, &causes);
  };
  const auto commit = [&] {
    if constexpr (!Half) {
      if (wave.instruction_execution_failed()) {
        return;
      }
      wave.set_trapsts(wave.trapsts() | causes);
      wave.raise_alu_causes(causes);
    }
  };
  if constexpr (OldCdna && requires {
                  inst.sdwa_dst_sel_;
                  inst.inst_.src0;
                }) {
    if (inst.inst_.src0 == SRC_SDWA) {
      modifiers |= RJ_INTERNAL_ARITH_ALU_SDWA |
                   uint64_t(inst.sdwa_omod_) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
                   (inst.sdwa_clamp_ ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0U);
      if constexpr (!Half) {
        causes = model_alu_causes<32>(wave, exec_mask, flags, modifiers, input.data);
      }
      uint32_t result[64]{};
      if (invoke(result, exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
        return;
      }
      for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
        if ((exec_mask >> lane) & 1) {
          sdwa::write_lane(inst, wave, destination, lane, result[lane]);
        }
      }
      commit();
      return;
    }
  }
  if constexpr (!Half) {
    causes = model_alu_causes<32>(wave, exec_mask, flags, modifiers, input.data);
  }
  // Half outputs use a zero-initialized staging word. The byte mask controls
  // zero extension versus preserving the destination's other half.
  const bool success =
      write_vector32_result(wave, registers, destination, exec_mask, invoke, /*allow_direct=*/!Half,
                            !Half                                      ? 0xF
                            : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC
                            : OldCdna                                  ? 0xF
                                                                       : 0x3);
  if (success) {
    commit();
  }
}

// Stage native FP32 math or integer exponents before SDWA byte placement.
// Only floating results forward output controls to the arithmetic library.
template <bool Floating = true, typename Inst>
inline void execute_cdna_float_unary(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                     FloatUnary64Function wave64, uint64_t flags,
                                     uint64_t modifiers, const Operand &destination,
                                     const Operand &source, bool rdna3, bool guest_rounding) {
  if (inst.inst_.src0 != SRC_SDWA) {
    execute_float_unary32(wave, wave32, wave64, flags, modifiers, destination, source, rdna3,
                          guest_rounding);
    return;
  }
  if constexpr (Floating) {
    modifiers |= RJ_INTERNAL_ARITH_ALU_SDWA | sdwa_float_modifiers(inst);
  }
  const auto write = [&](uint64_t exec_mask, auto invoke) {
    uint32_t result[64]{};
    if (invoke(result, exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      return false;
    }
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if (((exec_mask & wave.vgpr_write_mask()) >> lane) & 1) {
        sdwa::write_lane(inst, wave, destination, lane, result[lane]);
      }
    }
    return !wave.instruction_execution_failed();
  };
  // Preserve guest output rounding; native SDWA entry points clear core rounding themselves.
  execute_float_unary32_with_writer(wave, wave32, wave64, flags, modifiers, source, rdna3,
                                    Floating || guest_rounding, write);
}
} // namespace rocjitsu::amdgpu::arith
