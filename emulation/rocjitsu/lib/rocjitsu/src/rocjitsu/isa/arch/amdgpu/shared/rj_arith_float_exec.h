// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_conversion.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_arith/detail/rj_arith_math.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_cause_model.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_exceptions.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu::arith {
// Source observations follow EXEC even when DPP suppresses destination lanes.
// Evaluation and writes use EXEC intersected with the VGPR write mask.

using PseudoScalarFunction = int (*)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t *);

// Execute once regardless of EXEC, reading the source before committing the
// complete scalar destination. Rejected calls preserve destination and state.
inline void execute_pseudo_scalar(Wavefront &wave, PseudoScalarFunction function, uint64_t flags,
                                  uint64_t modifiers, const Operand &destination,
                                  const Operand &source, bool half) {
  if (half) {
    const unsigned denorm = wave.fp_denorm_mode_f16_f64();
    if (!(denorm & 1)) {
      flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
    }
    if (!(denorm & 2)) {
      flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
    }
    if (wave.fp16_ovfl()) {
      flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
    }
  }
  RegisterAccess registers(wave);
  const uint32_t input = registers.read_scalar(source);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result = 0, causes = 0;
  if (function(flags, modifiers, &result, input, &causes) != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  registers.write_scalar(destination, result);
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Forward encoded SDWA modifiers; rj-arith resolves the architecture's numerical policy.
// Profiles without SDWA instantiate the surrounding generated branch with zero controls.
template <typename Inst> inline uint64_t sdwa_float_modifiers(const Inst &inst) {
  if constexpr (requires {
                  inst.sdwa_omod_;
                  inst.sdwa_clamp_;
                }) {
    return uint64_t(inst.sdwa_omod_) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
           (inst.sdwa_clamp_ ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
  }
  return 0;
}

// Widen the staged SDWA byte before applying the inherited integer destination
// placement. Capture every source lane before writing an overlapping destination.
template <typename Inst>
inline void execute_fp8_widen_sdwa(Inst &inst, Wavefront &wave, Unary32Function wave32,
                                   Unary64Function wave64, const Operand &destination,
                                   const Operand &source) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec(), 1);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t flags = wave.cu().arithmetic_flags();
  int error = wave.wf_size() == 32 ? wave32(flags, uint32_t(exec_mask), 0, d, a.data)
                                   : wave64(flags, exec_mask, 0, d, a.data);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
}

// Convert and apply output modifiers in rj-arith, then place the SDWA result bytes.
// Validate arithmetic before any destination write.
template <typename Inst>
inline void execute_byte_conversion_sdwa(Inst &inst, Wavefront &wave, Unary32Function wave32,
                                         Unary64Function wave64, uint64_t flags,
                                         const Operand &destination, const Operand &source) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t modifiers = sdwa_float_modifiers(inst);
  const int error = wave.wf_size() == 32 ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data)
                                         : wave64(flags, exec_mask, modifiers, d, a.data);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
}

// Translate guest FP32 rounding, denormal, IEEE and architecture-specific clamp controls.
inline uint64_t float32_flags(const Wavefront &wave, uint64_t flags, bool rdna3) {
  flags |= uint64_t(wave.fp_round_mode_f32()) << 24;
  if (rdna3 && !wave.dx10_clamp()) {
    flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  const uint32_t denorm = wave.fp_denorm_mode_f32();
  if (!(denorm & 1)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (!(denorm & 2)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (wave.ieee_mode()) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  return flags;
}

// Widen BF16 and apply inherited SDWA numerical controls in rj-arith before byte placement.
// Source capture precedes writes to any overlapping destination.
template <typename Inst>
inline void execute_bf16_widen_sdwa(Inst &inst, Wavefront &wave, Unary32Function wave32,
                                    Unary64Function wave64, uint64_t flags,
                                    const Operand &destination, const Operand &source) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!exec_mask) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec(), 3);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t modifiers = sdwa_float_modifiers(inst);
  const uint64_t mode = modifiers ? RJ_INTERNAL_ARITH_CVT_SDWA | modifiers : 0;
  int error = wave.wf_size() == 32 ? wave32(flags, uint32_t(exec_mask), mode, d, a.data)
                                   : wave64(flags, exec_mask, mode, d, a.data);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
}

// Translate the shared FP16/FP64 rounding, denormal, IEEE and clamp controls.
inline uint64_t float16_f64_flags(const Wavefront &wave, uint64_t flags, bool rdna3) {
  flags |= uint64_t(wave.fp_round_mode_f16_f64()) << 24;
  const uint32_t denorm = wave.fp_denorm_mode_f16_f64();
  if (!(denorm & 1)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (!(denorm & 2)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (wave.ieee_mode()) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  if (rdna3 && !wave.dx10_clamp()) {
    flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  return flags;
}

// Add the FP16-only overflow control to the shared FP16/FP64 MODE fields.
inline uint64_t float16_flags(const Wavefront &wave, uint64_t flags, bool rdna3) {
  flags = float16_f64_flags(wave, flags, rdna3);
  return wave.fp16_ovfl() ? flags | RJ_INTERNAL_ARITH_FP16_OVFL : flags;
}

using FloatUnary32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *,
                                     uint32_t *);
using FloatUnary64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *, const uint32_t *,
                                     uint32_t *);

// Convert a staged SDWA source, retaining the legacy F16 prescaling order.
// SDWA owns only destination placement; errors commit neither results nor FP status.
// IntegerModifiers forwards CLAMP/OMOD to integer results, whose FP status they control.
template <sdwa::ResultFormat Format, bool IntegerModifiers = false, typename Inst>
inline void execute_conversion16_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                      FloatUnary64Function wave64, uint64_t flags,
                                      const Operand &destination, const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint64_t mode = 0;
  if constexpr (Format != sdwa::ResultFormat::NONE) {
    mode = RJ_INTERNAL_ARITH_CVT_SDWA | sdwa_float_modifiers(inst);
  } else if constexpr (IntegerModifiers) {
    mode = sdwa_float_modifiers(inst);
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  const int error = wave.wf_size() == 32
                        ? wave32(flags, uint32_t(exec_mask), mode, d, a.data, &causes)
                        : wave64(flags, exec_mask, mode, d, a.data, &causes);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Convert a staged SDWA word with numerical controls in rj-arith, then place its bytes.
// All inputs are read before writes; an error commits neither destinations nor FP status.
// IntegerModifiers forwards CLAMP/OMOD to integer results, whose FP status they control.
template <sdwa::ResultFormat Format, bool IntegerModifiers = false, typename Inst, typename Wave32,
          typename Wave64>
inline void execute_conversion32_sdwa(Inst &inst, Wavefront &wave, Wave32 wave32, Wave64 wave64,
                                      uint64_t flags, const Operand &destination,
                                      const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  const uint64_t mode =
      Format == sdwa::ResultFormat::NONE && !IntegerModifiers ? 0 : sdwa_float_modifiers(inst);
  // Some conversions have no architectural FP-status output parameter.
  const auto invoke = [&](auto call, auto mask) {
    if constexpr (requires { call(flags, mask, mode, d, a.data, &causes); }) {
      return call(flags, mask, mode, d, a.data, &causes);
    } else {
      return call(flags, mask, mode, d, a.data);
    }
  };
  const int error =
      wave.wf_size() == 32 ? invoke(wave32, uint32_t(exec_mask)) : invoke(wave64, exec_mask);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Convert staged normalized inputs before SDWA destination byte placement.
// Arithmetic modifiers are already staged; integer outputs ignore OMOD and clamp.
template <typename Inst, typename Narrow, typename Wide>
inline void execute_normalized_sdwa(Inst &inst, Wavefront &wave, Narrow wave32, Wide wave64,
                                    uint64_t flags, const Operand &destination,
                                    const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  uint32_t causes = 0;
  auto convert = [&](auto function, auto active) {
    if constexpr (requires { function(flags, active, 0, d, a.data, &causes); }) {
      return function(flags, active, sdwa_float_modifiers(inst), d, a.data, &causes);
    } else {
      return function(flags, active, 0, d, a.data);
    }
  };
  const int error =
      wave.wf_size() == 32 ? convert(wave32, uint32_t(exec_mask)) : convert(wave64, exec_mask);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// The conversion ABI consumes original lane words, guest format controls and DPP.
// source_bytes and destination_bytes describe the selected architectural halves.
template <bool FloatingInput, typename Inst, typename Narrow, typename Wide>
inline void execute_dpp_conversion(const Inst &inst, Wavefront &wave, Narrow wave32, Wide wave64,
                                   uint64_t flags, uint64_t modifiers, const Operand &destination,
                                   const Operand &source, uint8_t source_bytes = 0xf,
                                   uint8_t destination_bytes = 0xf) {
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  modifiers |= route.descriptor;
  if constexpr (FloatingInput && !requires { inst.inst_.omod; }) {
    modifiers |= (inst.dpp_modifiers_.absolute & 1 ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 (inst.dpp_modifiers_.negate & 1 ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u);
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, route.source_mask, source_bytes);
  if (wave.instruction_execution_failed()) {
    return;
  }
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  uint32_t causes = 0;
  auto convert = [&](uint32_t *d, uint64_t) {
    if constexpr (requires { wave32(flags, uint32_t(exec), modifiers, d, a.data, &causes); }) {
      return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec), modifiers, d, a.data, &causes)
                                  : wave64(flags, exec, modifiers, d, a.data, &causes);
    } else {
      return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec), modifiers, d, a.data)
                                  : wave64(flags, exec, modifiers, d, a.data);
    }
  };
  if (write_vector32_result(wave, registers, destination, stores, convert,
                            stores == route.write_mask && destination_bytes == 0xf,
                            destination_bytes)) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Convert selected FP16/integer halves, FP32/integer words and FP64 pairs.
// Pair selectors and byte masks describe layouts; flags describe FP formats.
// Rejected conversions commit neither destination words nor optional state.
template <typename Dest, typename Source>
inline void execute_float_conversion(
    Wavefront &wave, int (*wave32)(uint64_t, uint32_t, uint64_t, Dest, Source, uint32_t *),
    int (*wave64)(uint64_t, uint64_t, uint64_t, Dest, Source, uint32_t *), uint64_t flags,
    uint64_t modifiers, const Operand &destination, const Operand &source,
    uint8_t source_bytes = 0xF, uint8_t destination_bytes = 0xF) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  uint32_t causes = 0;
  const auto convert = [&](Source a) {
    const auto invoke = [&](Dest output, uint64_t write_mask) {
      uint32_t *state = &causes;
      return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, output, a, state)
                                  : wave64(flags, write_mask, modifiers, output, a, state);
    };
    if constexpr (std::is_same_v<Dest, uint32_t *>) {
      return write_vector32_result(wave, registers, destination, exec_mask, invoke,
                                   /*allow_direct=*/destination_bytes == 0xF, destination_bytes);
    } else {
      return write_vector64_result(wave, registers, destination, exec_mask, invoke);
    }
  };
  bool success;
  if constexpr (std::is_same_v<Source, const uint32_t *const *>) {
    VectorInput64 a(registers, wave, source, wave.exec());
    success = convert(a.data.data());
  } else {
    VectorInput32 a(registers, wave, source, wave.exec(), source_bytes);
    success = convert(a.data);
  }
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// RDNA SFUs consume original EXEC and the encoded DPP route. Register observation
// and writeback use the physical lanes and selected bytes, including aliased halves.
template <unsigned Bits, bool GuestRounding = false, typename Inst>
inline void execute_dpp_sfu(const Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                            FloatUnary64Function wave64, const Operand &destination,
                            const Operand &source, bool pre_gfx12) {
  static_assert(Bits == 16 || Bits == 32);
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  uint64_t modifiers = route.descriptor;
  if constexpr (requires { inst.inst_.omod; }) {
    modifiers |= ((inst.inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |
                 (uint64_t{inst.inst_.omod} * RJ_INTERNAL_ARITH_ALU_OMOD_2) |
                 (inst.inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
    if constexpr (Bits == 16) {
      modifiers |= uint64_t(vop3_opsel(inst.inst_) & 9) * RJ_INTERNAL_ARITH_ALU_HIGH_A;
    }
  } else {
    modifiers |= ((inst.dpp_modifiers_.absolute & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.dpp_modifiers_.negate & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u);
  }
  uint64_t flags = Bits == 16 ? float16_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12)
                              : float32_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12);
  if constexpr (!GuestRounding) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  const uint8_t source_bytes = Bits == 32                                 ? 0xf
                               : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xc
                                                                          : 3;
  const uint8_t dest_bytes = Bits == 32 ? 0xf : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xc : 3;
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, route.source_mask, source_bytes);
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  uint32_t causes = 0;
  if constexpr (Bits == 32) {
    causes = model_alu_causes<32>(wave, exec, flags, modifiers, a.data);
  }
  const bool success =
      !wave.instruction_execution_failed() &&
      write_vector32_result(
          wave, registers, destination, stores,
          [&](uint32_t *d, uint64_t) {
            return wave.wf_size() == 32
                       ? wave32(flags, uint32_t(exec), modifiers, d, a.data, &causes)
                       : wave64(flags, exec, modifiers, d, a.data, &causes);
          },
          /*allow_direct=*/Bits == 32 && stores == route.write_mask, dest_bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// RDNA SQRT passes the original EXEC and the encoded route to rj-arith.
// Register observation and writeback use the physical source and destination masks.
template <typename Inst>
inline void execute_dpp_sqrt_f32(const Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                 FloatUnary64Function wave64, const Operand &destination,
                                 const Operand &source, bool pre_gfx12) {
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  uint64_t modifiers = route.descriptor;
  if constexpr (requires { inst.inst_.omod; }) {
    modifiers |= ((inst.inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |
                 (uint64_t{inst.inst_.omod} * RJ_INTERNAL_ARITH_ALU_OMOD_2) |
                 (inst.inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
  } else {
    modifiers |= ((inst.dpp_modifiers_.absolute & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.dpp_modifiers_.negate & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u);
  }
  const uint64_t flags = float32_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12) &
                         ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, route.source_mask);
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  uint32_t causes = model_alu_causes<32>(wave, exec, flags, modifiers, a.data);
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *d, uint64_t) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec), modifiers, d, a.data, &causes)
                                    : wave64(flags, exec, modifiers, d, a.data, &causes);
      },
      /*allow_direct=*/stores == route.write_mask);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Execute with guest FP modes and routed operands.
// Rejected calls commit neither results nor state.
// Exponent extraction returns an integer and ignores guest arithmetic rounding.
template <typename Write>
inline void execute_float_unary32_with_writer(Wavefront &wave, FloatUnary32Function wave32,
                                              FloatUnary64Function wave64, uint64_t flags,
                                              uint64_t modifiers, const Operand &source, bool rdna3,
                                              bool guest_rounding, Write write) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float32_flags(wave, flags, rdna3);
  if (!guest_rounding) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  uint32_t causes = model_alu_causes<32>(wave, exec_mask, flags, modifiers, a.data);
  const bool success =
      !wave.instruction_execution_failed() &&
      write(exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, state)
                   : wave64(flags, write_mask, modifiers, d, a.data, state);
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Publish FP32 unary results, staging when DPP suppresses destination writes.
inline void execute_float_unary32(Wavefront &wave, FloatUnary32Function wave32,
                                  FloatUnary64Function wave64, uint64_t flags, uint64_t modifiers,
                                  const Operand &destination, const Operand &source, bool rdna3,
                                  bool guest_rounding = false) {
  execute_float_unary32_with_writer(wave, wave32, wave64, flags, modifiers, source, rdna3,
                                    guest_rounding, [&](uint64_t exec_mask, auto invoke) {
                                      RegisterAccess registers(wave);
                                      return write_vector32_result(
                                          wave, registers, destination, exec_mask, invoke,
                                          (exec_mask & ~wave.vgpr_write_mask()) == 0);
                                    });
}

// The arithmetic ABI permutes its first input against original EXEC. The VM
// observes the physical VGPR reads and commits only participating destination bytes.
template <unsigned Bits, bool GuestRounding, typename Inst, typename W32, typename W64,
          typename... Rest>
inline void execute_dpp_selection(const Inst &inst, Wavefront &wave, W32 wave32, W64 wave64,
                                  bool pre_gfx12, const Operand &destination, const Operand &first,
                                  const Rest &...rest) {
  static_assert(Bits == 16 || Bits == 32);
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  constexpr unsigned sources = (2u << sizeof...(Rest)) - 1;
  uint64_t mode = route.descriptor;
  if constexpr (requires { inst.inst_.omod; }) {
    mode |= (inst.inst_.neg & sources) * RJ_INTERNAL_ARITH_ALU_NEG_A |
            (inst.inst_.abs & sources) * RJ_INTERNAL_ARITH_ALU_ABS_A |
            uint64_t(inst.inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
            (inst.inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
    if constexpr (Bits == 16) {
      mode |= uint64_t(vop3_opsel(inst.inst_) & (sources | 8u)) * RJ_INTERNAL_ARITH_ALU_HIGH_A;
    }
  } else {
    mode |= (inst.dpp_modifiers_.negate & sources) * RJ_INTERNAL_ARITH_ALU_NEG_A |
            (inst.dpp_modifiers_.absolute & sources) * RJ_INTERNAL_ARITH_ALU_ABS_A;
  }
  uint64_t flags = Bits == 16 ? float16_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12)
                              : float32_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12);
  if constexpr (!GuestRounding) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  const auto bytes = [&](uint32_t high) -> uint8_t {
    return Bits == 32 ? 0xf : (mode & high) ? 0xc : 3;
  };
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, first, route.source_mask, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_A));
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  uint32_t causes = 0;
  const bool success = [&]<size_t... I>(std::index_sequence<I...>) {
    std::array<VectorInput32, sizeof...(Rest)> operands{
        VectorInput32(registers, wave, rest, exec, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_B << I))...};
    if constexpr (Bits == 32) {
      causes = model_alu_causes<32>(wave, exec, flags, mode, a.data, operands[I].data...);
    }
    return !wave.instruction_execution_failed() &&
           write_vector32_result(
               wave, registers, destination, stores,
               [&](uint32_t *d, uint64_t) {
                 return wave.wf_size() == 32
                            ? wave32(flags, uint32_t(exec), mode, d, a.data, operands[I].data...,
                                     &causes)
                            : wave64(flags, exec, mode, d, a.data, operands[I].data..., &causes);
               },
               Bits == 32 && stores == route.write_mask, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_D));
  }(std::index_sequence_for<Rest...>{});
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Round and apply output modifiers in rj-arith before SDWA byte placement.
// Stage results so aliased source/destination windows stay valid.
template <typename Inst>
inline void execute_float_round_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                     FloatUnary64Function wave64, uint64_t flags,
                                     const Operand &destination, const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  flags = float32_flags(wave, flags, true);
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t modifiers = sdwa_float_modifiers(inst);
  uint32_t causes = model_alu_causes<32>(wave, exec_mask, flags, modifiers, a.data);
  const int error = wave.wf_size() == 32
                        ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, &causes)
                        : wave64(flags, exec_mask, modifiers, d, a.data, &causes);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  if (!wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Execute FP64 unary operations on low/high VGPR pairs. Integral operations
// use their named rounding rule; FRACT subtraction and OMOD use guest rounding.
// FREXP exponent extraction writes one integer word and ignores floating CLAMP.
template <typename Dest>
inline void execute_float_unary64(Wavefront &wave,
                                  int (*wave32)(uint64_t, uint32_t, uint64_t, Dest,
                                                const uint32_t *const *, uint32_t *),
                                  std::type_identity_t<int (*)(uint64_t, uint64_t, uint64_t, Dest,
                                                               const uint32_t *const *, uint32_t *)>
                                      wave64,
                                  uint64_t flags, uint64_t modifiers, const Operand &destination,
                                  const Operand &source, bool rdna3) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_f64_flags(wave, flags, rdna3);
  constexpr bool integer_result = std::is_same_v<Dest, uint32_t *>;
  if constexpr (integer_result) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source, wave.exec());
  uint32_t causes = model_alu_causes<64>(wave, exec_mask, flags, modifiers, a.data.data());
  const auto invoke = [&](Dest output, uint64_t write_mask) {
    uint32_t *state = &causes;
    return wave.wf_size() == 32
               ? wave32(flags, uint32_t(write_mask), modifiers, output, a.data.data(), state)
               : wave64(flags, write_mask, modifiers, output, a.data.data(), state);
  };
  bool success;
  if constexpr (integer_result) {
    success = write_vector32_result(wave, registers, destination, exec_mask, invoke);
  } else {
    success = write_vector64_result(wave, registers, destination, exec_mask, invoke);
  }
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

using FloatBinary32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *, const uint32_t *,
                                      const uint32_t *, uint32_t *);
using FloatBinary64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *, const uint32_t *,
                                      const uint32_t *, uint32_t *);

// Execute a binary FP64 operation with guest denormal, IEEE and clamp policies.
// Guest rounding is independent of the default host rounding mode.
inline void execute_float_binary64(Wavefront &wave, auto wave32, auto wave64, uint64_t flags,
                                   uint64_t modifiers, const Operand &destination,
                                   const Operand &source, const Operand &rhs, bool rdna3) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_f64_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source, wave.exec());
  VectorInput64 b(registers, wave, rhs, wave.exec());
  uint32_t causes =
      model_alu_causes<64>(wave, exec_mask, flags, modifiers, a.data.data(), b.data.data());
  const bool success = write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data.data(), b.data.data(),
                            state)
                   : wave64(flags, write_mask, modifiers, d, a.data.data(), b.data.data(), state);
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Consume an FP64 pair and one integer word, then commit an FP64 pair.
// Guest rounding and clamp policy are translated here, as for other FP64 operations.
inline void execute_float64_word(Wavefront &wave,
                                 decltype(&rj_internal_arith_v_ldexp_f64_w32_gfx12) wave32,
                                 decltype(&rj_internal_arith_v_ldexp_f64_w64_gfx12) wave64,
                                 uint64_t flags, uint64_t modifiers, const Operand &destination,
                                 const Operand &source, const Operand &integer, bool rdna3,
                                 bool ldexp, bool preop_rounding = false) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_f64_flags(wave, flags, rdna3);
  // RDNA TRIG_PREOP ignores rounding; CDNA still uses it for OMOD scaling.
  if (!ldexp && !preop_rounding) {
    flags &= ~(RJ_INTERNAL_ARITH_FP_ROUND_MASK | RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF);
  }
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, source, wave.exec());
  VectorInput32 b(registers, wave, integer, wave.exec());
  uint32_t causes = model_alu_causes<64>(wave, exec_mask, flags, modifiers, a.data.data(), b.data);
  const bool success = write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data.data(), b.data, state)
                   : wave64(flags, write_mask, modifiers, d, a.data.data(), b.data, state);
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Pack two converted values into a full destination word. Half sources read
// only their selected bytes; these fixed-rounding conversions ignore guest MODE.
// Commit vector results and optional state only after a successful rj-arith call.
template <bool Routed = false, typename Narrow, typename Wide>
inline void execute_float_pack(Wavefront &wave, Narrow wave32, Wide wave64, uint64_t flags,
                               uint64_t modifiers, const Operand &destination, const Operand &lhs,
                               const Operand &rhs, bool half_sources,
                               uint8_t destination_bytes = 0xF, const NativeDpp &route = {}) {
  // DPP routes only A. B and the full packed result belong to the writing lane.
  const uint64_t writes = (Routed ? route.write_mask : wave.exec()) & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  const uint8_t a_bytes =
      half_sources ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3) : 0xF;
  const uint8_t b_bytes =
      half_sources ? (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 0xC : 0x3) : 0xF;
  VectorInput32 a(registers, wave, lhs, Routed ? route.source_mask : wave.exec(), a_bytes);
  // B remains an architectural read under incoming EXEC even when a row suppresses its write.
  VectorInput32 b(registers, wave, rhs, wave.exec(), b_bytes);
  if constexpr (Routed) {
    modifiers |= route.descriptor;
  }
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, writes,
      [&](uint32_t *d, uint64_t write_mask) {
        const uint64_t exec = Routed ? wave.exec() : write_mask;
        auto pack = [&](auto function, auto active) {
          if constexpr (requires {
                          function(flags, active, modifiers, d, a.data, b.data, &causes);
                        }) {
            return function(flags, active, modifiers, d, a.data, b.data, &causes);
          } else {
            return function(flags, active, modifiers, d, a.data, b.data);
          }
        };
        return wave.wf_size() == 32 ? pack(wave32, uint32_t(exec)) : pack(wave64, exec);
      },
      /*allow_direct=*/destination_bytes == 0xF && (!Routed || writes == route.write_mask),
      destination_bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Convert and finalize packed halves in rj-arith before SDWA byte placement.
// Both inputs are captured before any overlapping destination is written.
template <typename Inst>
inline void execute_packed_rtz_sdwa(Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                    FloatBinary64Function wave64, uint64_t flags,
                                    const Operand &destination, const Operand &lhs,
                                    const Operand &rhs) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  // Preserve the generator's F32 input/F16 output denormal flags.
  if (wave.ieee_mode()) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  if (!wave.dx10_clamp()) {
    flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  const uint64_t modifiers = RJ_INTERNAL_ARITH_CVT_SDWA | sdwa_float_modifiers(inst);
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const int error = wave.wf_size() == 32
                        ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, b.data, &causes)
                        : wave64(flags, exec_mask, modifiers, d, a.data, b.data, &causes);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Use the original EXEC for routing and retain the ordinary non-routed source observations.
template <bool MaskUniformRhs = false, typename Inst>
inline void execute_dpp_binary_f32(const Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                   FloatBinary64Function wave64, const Operand &destination,
                                   const Operand &lhs, const Operand &rhs, bool pre_gfx12) {
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  uint64_t modifiers = route.descriptor;
  if constexpr (requires { inst.inst_.omod; }) {
    modifiers |= ((inst.inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |
                 ((inst.inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |
                 ((inst.inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |
                 (uint64_t{inst.inst_.omod} * RJ_INTERNAL_ARITH_ALU_OMOD_2) |
                 (inst.inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
  } else {
    modifiers |= ((inst.dpp_modifiers_.absolute & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |
                 ((inst.dpp_modifiers_.absolute & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |
                 ((inst.dpp_modifiers_.negate & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |
                 ((inst.dpp_modifiers_.negate & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u);
  }
  const uint64_t flags = float32_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, route.source_mask);
  // GFX1150 ADD resolves a uniform RHS only when a result lane participates.
  // Its VGPR RHS still observes the original EXEC, including suppressed rows.
  uint64_t rhs_lanes = exec;
  if constexpr (MaskUniformRhs) {
    if (!route.write_mask && !rhs.decoded_vgpr()) {
      rhs_lanes = 0;
    }
  }
  VectorInput32 b(registers, wave, rhs, rhs_lanes);
  const uint64_t stores = route.write_mask & wave.vgpr_write_mask();
  uint32_t causes = model_alu_causes<32>(wave, exec, flags, modifiers, a.data, b.data);
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *d, uint64_t) {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(exec), modifiers, d, a.data, b.data, &causes)
                   : wave64(flags, exec, modifiers, d, a.data, b.data, &causes);
      },
      /*allow_direct=*/stores == route.write_mask);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Execute binary arithmetic and let the library compute optional FP causes.
template <typename Write>
inline void execute_float_binary32_with_writer(Wavefront &wave, FloatBinary32Function wave32,
                                               FloatBinary64Function wave64, uint64_t flags,
                                               uint64_t modifiers, const Operand &lhs,
                                               const Operand &rhs, bool rdna3, Write write) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t write_mask = wave.exec() & wave.vgpr_write_mask();
  flags = float32_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t causes = model_alu_causes<32>(wave, write_mask, flags, modifiers, a.data, b.data);
  auto invoke = [&](uint32_t *d, uint64_t mask) {
    return wave.wf_size() == 32
               ? wave32(flags, uint32_t(mask), modifiers, d, a.data, b.data, &causes)
               : wave64(flags, mask, modifiers, d, a.data, b.data, &causes);
  };
  bool success;
  if (!write_mask) {
    // Active EXEC still requires semantics validation even when DPP writes nothing.
    success = invoke(nullptr, 0) == RJ_INTERNAL_ARITH_SUCCESS;
    if (!success) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    }
  } else {
    success = write(invoke);
  }
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Publish ordinary results directly; SDWA supplies its own destination transform.
inline void execute_float_binary32(Wavefront &wave, FloatBinary32Function wave32,
                                   FloatBinary64Function wave64, uint64_t flags, uint64_t modifiers,
                                   const Operand &destination, const Operand &lhs,
                                   const Operand &rhs, bool rdna3) {
  execute_float_binary32_with_writer(
      wave, wave32, wave64, flags, modifiers, lhs, rhs, rdna3, [&](auto invoke) {
        RegisterAccess registers(wave);
        return write_vector32_result(wave, registers, destination,
                                     wave.exec() & wave.vgpr_write_mask(), invoke);
      });
}

// Evaluate A * B + C, including explicit accumulator/literal operands. Rejected
// calls commit neither vector results nor optional architectural state.
template <bool Dx9, typename Wave32Function, typename Wave64Function>
inline void execute_float_fma32(Wavefront &wave, Wave32Function wave32, Wave64Function wave64,
                                uint64_t flags, uint64_t modifiers, const Operand &destination,
                                const Operand &lhs, const Operand &rhs, const Operand &addend,
                                bool rdna3) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float32_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  VectorInput32 c(registers, wave, addend, wave.exec());
  uint32_t causes =
      Dx9 ? 0 : model_alu_causes<32>(wave, exec_mask, flags, modifiers, a.data, b.data, c.data);
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        if constexpr (Dx9) {
          return wave.wf_size() == 32
                     ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, c.data)
                     : wave64(flags, write_mask, modifiers, d, a.data, b.data, c.data);
        } else {
          return wave.wf_size() == 32
                     ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, c.data,
                              &causes)
                     : wave64(flags, write_mask, modifiers, d, a.data, b.data, c.data, &causes);
        }
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

using FloatTernaryWave32Function = int (*)(uint64_t, uint32_t, uint64_t, uint32_t *,
                                           const uint32_t *, const uint32_t *, const uint32_t *,
                                           uint32_t *);
using FloatTernaryWave64Function = int (*)(uint64_t, uint64_t, uint64_t, uint32_t *,
                                           const uint32_t *, const uint32_t *, const uint32_t *,
                                           uint32_t *);

// Mixed FMA consumes one word per source and writes an FP32 word or selected
// FP16 half. Radeon inline FP16 constants occupy the low half of one word.
// Guest input denormals follow each source format. All sources precede
// destination stores; optional state is committed only after a successful call.
inline void execute_mixed_fma(Wavefront &wave, FloatTernaryWave32Function wave32,
                              FloatTernaryWave64Function wave64, uint64_t flags, uint64_t modifiers,
                              const Operand &destination, const Operand &lhs, const Operand &rhs,
                              const Operand &third, unsigned narrow_sources,
                              uint8_t destination_bytes, bool rdna3, bool gfx908 = false,
                              const NativeDpp *route = nullptr) {
  const uint64_t eligible = route ? route->write_mask : wave.exec();
  const uint64_t stores = eligible & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  const unsigned half_sources = unsigned((modifiers >> 13) & 7);
  const bool half_output = destination_bytes != 0xF;
  const unsigned denorm32 = wave.fp_denorm_mode_f32();
  const unsigned denorm16 = gfx908 ? denorm32 : wave.fp_denorm_mode_f16_f64();
  const unsigned rounding = half_output ? wave.fp_round_mode_f16_f64() : wave.fp_round_mode_f32();
  flags |= uint64_t(rounding) << 24;
  // gfx908 rounds to guest FP32 before its independently rounded half result.
  if (gfx908 && half_output) {
    flags |= uint64_t(wave.fp_round_mode_f32()) << 28;
  }
  if (rdna3 && !wave.dx10_clamp()) {
    flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;
  }
  if ((denorm32 ^ denorm16) & 1) {
    flags |= denorm16 & 1 ? RJ_INTERNAL_ARITH_FP_PRESERVE_INPUT_DENORMALS_F16
                          : RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS_F16;
  }
  if (!(denorm32 & 1)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;
  }
  if (!((half_output ? denorm16 : denorm32) & 2)) {
    flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  }
  if (wave.ieee_mode()) {
    flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;
  }
  if (half_output && wave.fp16_ovfl()) {
    flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  RegisterAccess registers(wave);
  const auto source_bytes = [&](unsigned source) -> uint8_t {
    if (!(half_sources & (1u << source))) {
      return 0xF;
    }
    return modifiers & (RJ_INTERNAL_ARITH_ALU_HIGH_A << source) ? 0xC : 0x3;
  };
  // The routed operation observes A as a physical word before selecting its
  // half. Unpermuted B/C retain their selected-byte reads under incoming EXEC.
  const unsigned replicate = narrow_sources && !arch_is_rdna(wave.cu().arch()) ? narrow_sources : 0;
  PackedFloatInput a(registers, wave, lhs, route ? route->source_mask : wave.exec(),
                     narrow_sources & 1, replicate & 1, false, route ? 0xf : source_bytes(0));
  PackedFloatInput b(registers, wave, rhs, wave.exec(), narrow_sources & 2, replicate & 2, false,
                     source_bytes(1));
  PackedFloatInput c(registers, wave, third, wave.exec(), narrow_sources & 4, replicate & 4, false,
                     source_bytes(2));
  if (route) {
    modifiers |= route->descriptor;
  }
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *d, uint64_t write_mask) {
        const uint64_t exec = route ? wave.exec() : write_mask;
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(exec), modifiers, d, a.data, b.data, c.data, state)
                   : wave64(flags, exec, modifiers, d, a.data, b.data, c.data, state);
      },
      !half_output && (!route || stores == eligible), destination_bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Convert A to a byte, insert it at the per-lane position B in the preserved
// word C. Only A is permuted by DPP. The library applies guest FP32 rounding.
// Snapshot every source before committing D or optional exception causes.
inline void execute_byte_pack(Wavefront &wave, FloatTernaryWave32Function wave32,
                              FloatTernaryWave64Function wave64, uint64_t flags, uint64_t modifiers,
                              const Operand &destination, const Operand &value,
                              const Operand &selector, const Operand &preserved,
                              const NativeDpp *route = nullptr) {
  const uint64_t eligible = route ? route->write_mask : wave.exec();
  const uint64_t stores = eligible & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  // Only A is routed. Like the other pack helpers, the unpermuted operands are
  // read under incoming EXEC even where row, bank or source filtering skips the write.
  VectorInput32 a(registers, wave, value, route ? route->source_mask : wave.exec());
  VectorInput32 b(registers, wave, selector, wave.exec());
  VectorInput32 c(registers, wave, preserved, wave.exec());
  if (route) {
    modifiers |= route->descriptor;
  }
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *d, uint64_t write_mask) {
        const uint64_t exec = route ? wave.exec() : write_mask;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(exec), modifiers, d, a.data, b.data, c.data, &causes)
                   : wave64(flags, exec, modifiers, d, a.data, b.data, c.data, &causes);
      },
      !route || stores == eligible);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// gfx1250 BF16 mixed inputs select raw halves, including inline FP32 encodings.
// The inherited model preserves denormals and uses guest rounding only for BF16
// results. Register observations retain selected source/destination byte masks.
inline void execute_mixed_bf16(Wavefront &wave, FloatTernaryWave32Function function, uint64_t flags,
                               uint64_t modifiers, const Operand &destination, const Operand &lhs,
                               const Operand &rhs, const Operand &third,
                               uint8_t destination_bytes) {
  if (!wave.exec()) {
    return;
  }
  flags |=
      uint64_t(destination_bytes == 0xF ? wave.fp_round_mode_f32() : wave.fp_round_mode_f16_f64())
      << 24;
  const auto source_bytes = [&](unsigned source) -> uint8_t {
    if (!(modifiers & (RJ_INTERNAL_ARITH_MIX_BF16_A << source))) {
      return 0xF;
    }
    return modifiers & (RJ_INTERNAL_ARITH_ALU_HIGH_A << source) ? 0xC : 0x3;
  };
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec(), source_bytes(0));
  VectorInput32 b(registers, wave, rhs, wave.exec(), source_bytes(1));
  VectorInput32 c(registers, wave, third, wave.exec(), source_bytes(2));
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, wave.exec() & wave.vgpr_write_mask(),
      [&](uint32_t *d, uint64_t write_mask) {
        return function(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, c.data, &causes);
      },
      destination_bytes == 0xF, destination_bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Packed BF16 consumes raw words and only MODE.FP16_OVFL affects arithmetic.
// Stage sources before writes; each independent 32-lane block reuses one API.
template <bool Ternary, typename Function>
inline void execute_packed_bf16(Wavefront &wave, Function function, uint64_t modifiers,
                                const Operand &destination, const Operand &lhs, const Operand &rhs,
                                const Operand *third) {
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  std::optional<VectorInput32> c;
  if constexpr (Ternary) {
    c.emplace(registers, wave, *third, wave.exec());
  }
  uint64_t flags = wave.cu().arithmetic_flags();
  if (wave.fp16_ovfl()) {
    flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, wave.exec() & wave.vgpr_write_mask(),
      [&](uint32_t *d, uint64_t write_mask) {
        for (uint32_t first = 0; first < wave.wf_size(); first += 32) {
          uint32_t *out = d + first;
          const uint32_t *x = a.data + first, *y = b.data + first;
          int error;
          if constexpr (Ternary) {
            const uint32_t *z = c->data + first;
            error =
                function(flags, uint32_t(write_mask >> first), modifiers, out, x, y, z, &causes);
          } else {
            error = function(flags, uint32_t(write_mask >> first), modifiers, out, x, y, &causes);
          }
          if (error != RJ_INTERNAL_ARITH_SUCCESS) {
            return error;
          }
        }
        return RJ_INTERNAL_ARITH_SUCCESS;
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// In compact packed DOT2 the DPP16 NEG and ABS bit positions select
// low-half and high-half negation, respectively, for both multiplicands.
inline uint64_t dpp_dot2_acc_signs(const dpp::SourceModifiers &dpp_modifiers) {
  return uint64_t(dpp_modifiers.negate & 3u) * RJ_INTERNAL_ARITH_DOT_NEG_LO_A |
         uint64_t(dpp_modifiers.absolute & 3u) * RJ_INTERNAL_ARITH_DOT_NEG_HI_A;
}

// DOT2 uses architecture-defined accumulation independent of guest MODE. DOT2ACC
// supplies old D as explicit C, so staged output retains the original addend.
template <bool Dpp = false>
inline void execute_dot2_f32(Wavefront &wave, FloatTernaryWave32Function wave32,
                             FloatTernaryWave64Function wave64, uint64_t flags, uint64_t modifiers,
                             const Operand &destination, const Operand &lhs, const Operand &rhs,
                             const Operand &addend, bool bf16, unsigned narrow_sources,
                             unsigned replicate_sources, NativeDpp route = {}) {
  const uint64_t written = Dpp ? route.write_mask : wave.exec();
  const uint64_t exec_mask = written & wave.vgpr_write_mask();
  const uint64_t source_a_mask = Dpp ? route.source_mask : wave.exec();
  if constexpr (Dpp) {
    modifiers |= route.descriptor;
  }
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  PackedFloatInput a(registers, wave, lhs, source_a_mask, narrow_sources & 1, replicate_sources & 1,
                     bf16);
  PackedFloatInput b(registers, wave, rhs, wave.exec(), narrow_sources & 2, replicate_sources & 2,
                     bf16);
  VectorInput32 c(registers, wave, addend, wave.exec());
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(Dpp ? wave.exec() : write_mask),
                                             modifiers, d, a.data, b.data, c.data, state)
                                    : wave64(flags, Dpp ? wave.exec() : write_mask, modifiers, d,
                                             a.data, b.data, c.data, state);
      },
      !Dpp || exec_mask == written);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// True16 DOT2 reads packed A/B and only the selected half of C. Partial write
// views preserve the other destination half without an architectural read of D.
template <bool Dpp = false>
inline void execute_dot2_f16(Wavefront &wave, FloatTernaryWave32Function wave32,
                             FloatTernaryWave64Function wave64, uint64_t flags, uint64_t modifiers,
                             const Operand &destination, const Operand &lhs, const Operand &rhs,
                             const Operand &addend, bool bf16, unsigned narrow_sources,
                             unsigned replicate_sources, NativeDpp route = {}) {
  const uint64_t written = Dpp ? route.write_mask : wave.exec();
  const uint64_t exec_mask = written & wave.vgpr_write_mask();
  const uint64_t source_a_mask = Dpp ? route.source_mask : wave.exec();
  if constexpr (Dpp) {
    modifiers |= route.descriptor;
  }
  if (!wave.exec()) {
    return;
  }
  // Fixed RNE/denormal rules are owned by rj-arith, not the guest MODE register.
  if (wave.fp16_ovfl()) {
    flags |= RJ_INTERNAL_ARITH_FP16_OVFL;
  }
  RegisterAccess registers(wave);
  PackedFloatInput a(registers, wave, lhs, source_a_mask, narrow_sources & 1, replicate_sources & 1,
                     bf16);
  PackedFloatInput b(registers, wave, rhs, wave.exec(), narrow_sources & 2, replicate_sources & 2,
                     bf16);
  // Inline accumulators replicate their formatted low half before OPSEL; raw
  // register and literal carriers retain their independently selected halves.
  const bool replicate_c = replicate_sources & 4;
  PackedFloatInput c(registers, wave, addend, wave.exec(), false, replicate_c, bf16,
                     replicate_c                                ? 0x3
                     : modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 0xC
                                                                : 0x3);
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(Dpp ? wave.exec() : write_mask),
                                             modifiers, d, a.data, b.data, c.data, state)
                                    : wave64(flags, Dpp ? wave.exec() : write_mask, modifiers, d,
                                             a.data, b.data, c.data, state);
      },
      /*allow_direct=*/false, modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC : 0x3);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// gfx942/gfx950 low-half writes clear the high half; high-half writes preserve the low half.
struct HalfUnaryWriter {
  bool low_zeroes_high = false;
  template <typename Invoke>
  bool operator()(Wavefront &wave, RegisterAccess &registers, const Operand &destination,
                  uint64_t exec_mask, Invoke invoke, uint8_t byte_mask) const {
    if (low_zeroes_high && byte_mask == 0x3) {
      byte_mask = 0xf;
    }
    return write_vector32_result(wave, registers, destination, exec_mask, invoke,
                                 /*allow_direct=*/false, byte_mask);
  }
};

// Place bytes from a library-finalized SDWA half result; ordinary encodings retain
// the usual half destination policy. Arithmetic and output controls stay in rj-arith.
template <typename Inst> inline auto sdwa_half_math_writer(Inst &inst) {
  return [&inst](Wavefront &wave, RegisterAccess &registers, const Operand &destination,
                 uint64_t exec_mask, auto invoke, uint8_t byte_mask) {
    if (inst.inst_.src0 != SRC_SDWA) {
      return HalfUnaryWriter{true}(wave, registers, destination, exec_mask, invoke, byte_mask);
    }
    if (wave.instruction_execution_failed()) {
      return false;
    }
    std::array<uint32_t, 64> result{};
    if (invoke(result.data(), exec_mask) != RJ_INTERNAL_ARITH_SUCCESS) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      return false;
    }
    for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
      if (exec_mask & (uint64_t{1} << lane)) {
        sdwa::write_lane(inst, wave, destination, lane, result[lane]);
      }
    }
    return !wave.instruction_execution_failed();
  };
}

// Fixed-rounding cores can still use guest rounding for FRACT or output scaling.
// Routed VOP1 halves and explicit VOP3 selectors both
// preserve the destination's other half, including when source and destination alias.
template <typename Writer = HalfUnaryWriter>
inline void execute_float_unary16(Wavefront &wave, FloatUnary32Function wave32,
                                  FloatUnary64Function wave64, uint64_t flags, uint64_t modifiers,
                                  const Operand &destination, const Operand &source, bool rdna3,
                                  bool guest_rounding = false, bool zero_extend_low = false,
                                  Writer write = {}) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, rdna3);
  if (!guest_rounding) {
    flags &= ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3);
  uint32_t causes = 0;
  const uint8_t byte_mask = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC
                            : zero_extend_low                        ? 0xF
                                                                     : 0x3;
  const bool success = write(
      wave, registers, destination, exec_mask,
      [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, state)
                   : wave64(flags, write_mask, modifiers, d, a.data, state);
      },
      byte_mask);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Extract exponents from staged SDWA sources and apply integer destination placement.
// Arithmetic runs for the whole wave before any aliased destination is published.
template <typename Inst>
inline void execute_half_exponent_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                       FloatUnary64Function wave64, uint64_t flags,
                                       const Operand &destination, const Operand &source,
                                       uint64_t modifiers = 0) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_f64_flags(wave, flags, true) & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec(), 0x3);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const int status = wave.wf_size() == 32
                         ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, &causes)
                         : wave64(flags, exec_mask, modifiers, d, a.data, &causes);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  if (!wave.instruction_execution_failed() && causes) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Apply SDWA floating modifiers to semantic half results before destination placement.
// Capture every input before publishing aliased outputs or architectural status.
template <typename Inst>
inline void execute_float_binary16_sdwa(Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                        FloatBinary64Function wave64, uint64_t flags,
                                        const Operand &destination, const Operand &lhs,
                                        const Operand &rhs, bool use_sdwa_modifiers = false) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  flags = float16_flags(wave, flags, true);
  const uint64_t modifiers =
      sdwa_float_modifiers(inst) | (use_sdwa_modifiers ? RJ_INTERNAL_ARITH_ALU_SDWA : 0);
  RegisterAccess registers(wave);
  // SDWA staging supplies narrow read masks; unstaged DWORD sources need all bytes.
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const int status = wave.wf_size() == 32
                         ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, b.data, &causes)
                         : wave64(flags, exec_mask, modifiers, d, a.data, b.data, &causes);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      // Arithmetic already applied scaling and clamp; only byte placement remains.
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

// Read the physical DPP source lanes. Arithmetic observes unpermuted sources under EXEC;
// LDEXP and FIXUP acquire them only for participating result lanes.
template <bool Half, bool Arithmetic, bool Accumulate, bool Silent = false, typename Inst,
          typename Narrow, typename Wide, typename... Third>
inline void execute_dpp_float_operands(const Inst &inst, Wavefront &wave, Narrow wave32,
                                       Wide wave64, bool pre_gfx12, const Operand &destination,
                                       const Operand &lhs, const Operand &rhs,
                                       const Third &...third) {
  static_assert(sizeof...(Third) <= 1);
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  uint64_t modifiers = route.descriptor;
  if constexpr (requires { inst.inst_.omod; }) {
    // LDEXP's B is a signed exponent. FIXUP's A, B and C are floating inputs.
    constexpr unsigned sources = Accumulate ? 3 : sizeof...(Third) ? 7 : Arithmetic ? 3 : 1;
    modifiers |= (inst.inst_.neg & sources) * RJ_INTERNAL_ARITH_ALU_NEG_A |
                 (inst.inst_.abs & sources) * RJ_INTERNAL_ARITH_ALU_ABS_A |
                 uint64_t(inst.inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |
                 (inst.inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);
    if constexpr (Half) {
      modifiers |=
          uint64_t(vop3_opsel(inst.inst_) & (Accumulate ? 11 : 15)) * RJ_INTERNAL_ARITH_ALU_HIGH_A;
      if constexpr (Accumulate) {
        modifiers |= (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D) >> 1;
      }
    }
  } else {
    constexpr unsigned sources = Arithmetic ? 3 : 1;
    modifiers |= (inst.dpp_modifiers_.negate & sources) * RJ_INTERNAL_ARITH_ALU_NEG_A |
                 (inst.dpp_modifiers_.absolute & sources) * RJ_INTERNAL_ARITH_ALU_ABS_A;
  }
  const auto bytes = [&](uint32_t high) -> uint8_t {
    return Half ? (modifiers & high ? 0xc : 3) : 0xf;
  };
  const uint64_t flags = Half ? float16_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12)
                              : float32_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12);
  const uint64_t writes = route.write_mask & wave.vgpr_write_mask();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, route.source_mask, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_A));
  const uint64_t other_lanes = Arithmetic ? exec : route.write_mask;
  VectorInput32 b(registers, wave, rhs, other_lanes, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_B));
  uint32_t causes = 0;
  auto execute = [&](auto... extra) {
    return !wave.instruction_execution_failed() &&
           write_vector32_result(
               wave, registers, destination, writes,
               [&](uint32_t *dest, uint64_t) {
                 if constexpr (Silent) {
                   return wave.wf_size() == 32
                              ? wave32(flags, uint32_t(exec), modifiers, dest, a.data, b.data,
                                       extra...)
                              : wave64(flags, exec, modifiers, dest, a.data, b.data, extra...);
                 } else {
                   return wave.wf_size() == 32 ? wave32(flags, uint32_t(exec), modifiers, dest,
                                                        a.data, b.data, extra..., &causes)
                                               : wave64(flags, exec, modifiers, dest, a.data,
                                                        b.data, extra..., &causes);
                 }
               },
               /*allow_direct=*/!Half && writes == route.write_mask,
               bytes(RJ_INTERNAL_ARITH_ALU_HIGH_D));
  };
  bool success;
  if constexpr (sizeof...(Third)) {
    VectorInput32 c(registers, wave, third..., other_lanes, bytes(RJ_INTERNAL_ARITH_ALU_HIGH_C));
    if constexpr (!Half) {
      causes = model_alu_causes<32>(wave, exec, flags, modifiers, a.data, b.data, c.data);
    }
    success = execute(c.data);
  } else {
    if constexpr (!Half) {
      causes = model_alu_causes<32>(wave, exec, flags, modifiers, a.data, b.data);
    }
    success = execute();
  }
  if (success && !Silent) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// LDEXP's B is a signed exponent, and FIXUP's B/C are read only for participating result lanes.
template <bool Half, typename Inst, typename Narrow, typename Wide, typename... Third>
inline void execute_dpp_ldexp_or_fixup(const Inst &inst, Wavefront &wave, Narrow wave32,
                                       Wide wave64, bool pre_gfx12, const Operand &destination,
                                       const Operand &lhs, const Operand &rhs,
                                       const Third &...third) {
  execute_dpp_float_operands<Half, false, false>(inst, wave, wave32, wave64, pre_gfx12, destination,
                                                 lhs, rhs, third...);
}

template <bool SplitSource, typename Inst>
inline void execute_dpp_packed_fmac(const Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                    FloatBinary64Function wave64, bool pre_gfx12,
                                    const Operand &destination, const Operand &lhs,
                                    const Operand &rhs) {
  const uint64_t exec = wave.exec();
  if (!exec) {
    return;
  }
  const auto route = decode_native_dpp(inst, wave);
  const uint64_t mode = route.descriptor |
                        (inst.dpp_modifiers_.negate & 3) * RJ_INTERNAL_ARITH_ALU_NEG_A |
                        (inst.dpp_modifiers_.absolute & 3) * RJ_INTERNAL_ARITH_ALU_ABS_A;
  RegisterAccess registers(wave);
  VectorInput32 routed(registers, wave, lhs, route.source_mask, SplitSource ? 0xc : 0xf);
  const uint32_t *source = routed.data;
  std::array<uint32_t, 64> original{};
  if constexpr (SplitSource) {
    // GFX11 and newer route only A.hi. A.lo stays at each participating destination lane.
    VectorInput32 low(registers, wave, lhs, route.write_mask, 3);
    for (uint64_t lanes = route.write_mask | route.source_mask; lanes; lanes &= lanes - 1) {
      const unsigned lane = std::countr_zero(lanes);
      if ((route.write_mask >> lane) & 1) {
        original[lane] = low.data[lane] & 0xffffu;
      }
      if ((route.source_mask >> lane) & 1) {
        original[lane] |= routed.data[lane] & 0xffff0000u;
      }
    }
    source = original.data();
  }
  VectorInput32 b(registers, wave, rhs, exec);
  VectorInput32 c(registers, wave, destination, exec);
  const uint64_t writes = route.write_mask & wave.vgpr_write_mask();
  const uint64_t flags = float16_flags(wave, wave.cu().arithmetic_flags(), pre_gfx12);
  uint32_t causes = 0;
  const bool success =
      !wave.instruction_execution_failed() &&
      write_vector32_result(
          wave, registers, destination, writes,
          [&](uint32_t *d, uint64_t) {
            std::copy_n(c.data, wave.wf_size(), d);
            return wave.wf_size() == 32
                       ? wave32(flags, uint32_t(exec), mode, d, source, b.data, &causes)
                       : wave64(flags, exec, mode, d, source, b.data, &causes);
          },
          /*allow_direct=*/false);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Ordinary FP16 reads and writes selected halves. VOP2 operand wrappers already
// resolve their halves; VOP3 supplies explicit selectors. Rejected calls commit
// neither destination bytes nor optional state.
inline void execute_float_binary16(Wavefront &wave, FloatBinary32Function wave32,
                                   FloatBinary64Function wave64, uint64_t flags, uint64_t modifiers,
                                   const Operand &destination, const Operand &lhs,
                                   const Operand &rhs, bool rdna3, bool zero_extend_low = false) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3);
  VectorInput32 b(registers, wave, rhs, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 0xC : 0x3);
  // CDNA binary low-half results clear the upper half; the staged output is zero-initialized.
  const uint8_t bytes = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC
                        : zero_extend_low                        ? 0xF
                                                                 : 0x3;
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, state)
                   : wave64(flags, write_mask, modifiers, d, a.data, b.data, state);
      },
      /*allow_direct=*/false, bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Forward encoded SDWA modifiers; rj-arith resolves the architecture's numerical policy.
// Profiles without SDWA instantiate the surrounding generated branch with zero controls.

// Execute a three-input FP64 operation with supported guest controls and optional state.
// Acquire every source before stores, including aliased and delegated operands.
inline void execute_float_ternary64(Wavefront &wave, auto wave32, auto wave64, uint64_t flags,
                                    uint64_t modifiers, const Operand &destination,
                                    const Operand &lhs, const Operand &rhs, const Operand &third,
                                    bool rdna3) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_f64_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput64 a(registers, wave, lhs, wave.exec());
  VectorInput64 b(registers, wave, rhs, wave.exec());
  VectorInput64 c(registers, wave, third, wave.exec());
  uint32_t causes = model_alu_causes<64>(wave, exec_mask, flags, modifiers, a.data.data(),
                                         b.data.data(), c.data.data());
  const bool success = write_vector64_result(
      wave, registers, destination, exec_mask, [&](uint32_t *const *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, d,
                                             a.data.data(), b.data.data(), c.data.data(), state)
                                    : wave64(flags, write_mask, modifiers, d, a.data.data(),
                                             b.data.data(), c.data.data(), state);
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Execute a three-input FP32 operation with guest controls and optional state.
// Acquire every source before stores, including aliased and delegated operands.
inline void execute_float_ternary32(Wavefront &wave, FloatTernaryWave32Function wave32,
                                    FloatTernaryWave64Function wave64, uint64_t flags,
                                    uint64_t modifiers, const Operand &destination,
                                    const Operand &lhs, const Operand &rhs, const Operand &third,
                                    bool rdna3, const NativeDpp *route = nullptr) {
  const uint64_t eligible = route ? route->write_mask : wave.exec();
  const uint64_t stores = eligible & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float32_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  // DPP routes only A. Acquire the unpermuted B and C under the
  // original EXEC, including uniform operands when row/bank masks drop stores.
  VectorInput32 a(registers, wave, lhs, route ? route->source_mask : wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  VectorInput32 c(registers, wave, third, wave.exec());
  if (route) {
    modifiers |= route->descriptor;
  }
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, stores,
      [&](uint32_t *d, uint64_t write_mask) {
        const uint64_t exec = route ? wave.exec() : write_mask;
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(exec), modifiers, d, a.data, b.data, c.data, state)
                   : wave64(flags, exec, modifiers, d, a.data, b.data, c.data, state);
      },
      !route || stores == eligible);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Execute an FP16 operation with three explicit inputs. All selected source
// halves are acquired before committing destination bytes or optional state.
// Older CDNA low-half destinations may request a whole-word write that clears the high half.
inline void execute_float_ternary16(Wavefront &wave, FloatTernaryWave32Function wave32,
                                    FloatTernaryWave64Function wave64, uint64_t flags,
                                    uint64_t modifiers, const Operand &destination,
                                    const Operand &lhs, const Operand &rhs, const Operand &third,
                                    bool rdna3, bool zero_extend_low = false) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3);
  VectorInput32 b(registers, wave, rhs, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_B ? 0xC : 0x3);
  VectorInput32 c(registers, wave, third, wave.exec(),
                  modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_C ? 0xC : 0x3);
  // Legacy CDNA low-half writes clear the other half. Publish zeroes from the staged bank;
  // ordinary FMA/MAD operands restrict this write to their selected destination half.
  const uint8_t bytes = modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC
                        : zero_extend_low                        ? 0xF
                                                                 : 0x3;
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask,
      [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, c.data,
                            state)
                   : wave64(flags, write_mask, modifiers, d, a.data, b.data, c.data, state);
      },
      /*allow_direct=*/false, bytes);
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Packed binary operations acquire both inputs before stores; inline FP32 constants are
// narrowed into the low half. Rejected calls commit no results or state.
inline void execute_packed_binary16(Wavefront &wave, FloatBinary32Function wave32,
                                    FloatBinary64Function wave64, uint64_t flags,
                                    uint64_t modifiers, const Operand &destination,
                                    const Operand &lhs, const Operand &rhs, bool rdna3,
                                    unsigned narrow_sources) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  PackedFloatInput a(registers, wave, lhs, wave.exec(), narrow_sources & 1, false);
  PackedFloatInput b(registers, wave, rhs, wave.exec(), narrow_sources & 2, false);
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, state)
                   : wave64(flags, write_mask, modifiers, d, a.data, b.data, state);
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Apply the guest FP16 controls; commit results and optional causes together.
// Source transformation masks contain one bit per operand, in A/B/C order.
template <bool Accumulate, typename Wave32Function, typename Wave64Function>
inline void execute_packed_fma16(Wavefront &wave, Wave32Function wave32, Wave64Function wave64,
                                 uint64_t flags, uint64_t modifiers, const Operand &destination,
                                 const Operand &lhs, const Operand &rhs, const Operand &addend,
                                 bool rdna3, unsigned narrow_sources, unsigned replicate_sources) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, rdna3);
  RegisterAccess registers(wave);
  PackedFloatInput a(registers, wave, lhs, wave.exec(), narrow_sources & 1, replicate_sources & 1);
  PackedFloatInput b(registers, wave, rhs, wave.exec(), narrow_sources & 2, replicate_sources & 2);
  PackedFloatInput c(registers, wave, addend, wave.exec(), narrow_sources & 4,
                     replicate_sources & 4);
  uint32_t causes = 0;
  const bool success = write_vector32_result(
      wave, registers, destination, exec_mask, [&](uint32_t *d, uint64_t write_mask) {
        uint32_t *state = &causes;
        if constexpr (Accumulate) {
          // Staged output must start with the original accumulator. Direct
          // unobserved output already points at that same register storage.
          if (d != c.data) {
            std::copy_n(c.data, wave.wf_size(), d);
          }
          if (wave.wf_size() == 32) {
            return wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, state);
          }
          return wave64(flags, write_mask, modifiers, d, a.data, b.data, state);
        } else {
          if (wave.wf_size() == 32) {
            return wave32(flags, uint32_t(write_mask), modifiers, d, a.data, b.data, c.data, state);
          }
          return wave64(flags, write_mask, modifiers, d, a.data, b.data, c.data, state);
        }
      });
  if (success) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Forward encoded SDWA modifiers; rj-arith resolves the architecture's numerical policy.
// Profiles without SDWA instantiate the surrounding generated branch with zero controls.

// Evaluate and finalize packed FMAC in rj-arith before SDWA destination placement.
// Sources have already been selected/staged by the generated instruction wrapper.
template <typename Inst, typename Wave32Function, typename Wave64Function>
inline void execute_packed_fmac_sdwa(Inst &inst, Wavefront &wave, Wave32Function wave32,
                                     Wave64Function wave64, uint64_t flags, uint64_t modifiers,
                                     const Operand &destination, const Operand &lhs,
                                     const Operand &rhs) {
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  flags = float16_flags(wave, flags, true);
  modifiers |=
      RJ_INTERNAL_ARITH_ALU_SDWA | (sdwa_float_modifiers(inst) & RJ_INTERNAL_ARITH_ALU_CLAMP);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, wave.exec());
  VectorInput32 b(registers, wave, rhs, wave.exec());
  VectorInput32 c(registers, wave, destination, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64];
  std::copy_n(c.data, wave.wf_size(), result);
  uint32_t *d = result;
  uint32_t causes = 0;
  int status = wave.wf_size() == 32
                   ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, b.data, &causes)
                   : wave64(flags, exec_mask, modifiers, d, a.data, b.data, &causes);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask & (1ULL << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  if (!wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

// Extract an exponent from a staged SDWA source and publish integer-selected bytes.
// Encoded GFX10 CLAMP/OMOD gate causes even though the integer exponent is unchanged.
template <typename Inst>
inline void execute_exponent_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                  FloatUnary64Function wave64, uint64_t flags,
                                  const Operand &destination, const Operand &source,
                                  uint64_t modifiers = 0) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  flags = float32_flags(wave, flags, true) & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK;
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = model_alu_causes<32>(wave, exec_mask, flags, modifiers, a.data);
  const int error = wave.wf_size() == 32
                        ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, &causes)
                        : wave64(flags, exec_mask, modifiers, d, a.data, &causes);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask >> lane & 1) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  if (!wave.instruction_execution_failed()) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

template <bool PublishCauses = false, typename Inst>
inline void execute_float_unary_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                     FloatUnary64Function wave64, uint64_t flags,
                                     const Operand &destination, const Operand &source) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec());
  if (wave.instruction_execution_failed()) {
    return;
  }
  flags = float32_flags(wave, flags, true);
  uint32_t result[64]{};
  uint32_t *d = result;
  const uint64_t modifiers = RJ_INTERNAL_ARITH_ALU_SDWA | sdwa_float_modifiers(inst);
  const uint32_t modelled = model_alu_causes<32>(wave, exec_mask, flags, modifiers, a.data);
  uint32_t causes = 0;
  const int error = wave.wf_size() == 32
                        ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, &causes)
                        : wave64(flags, exec_mask, modifiers, d, a.data, &causes);
  if (error != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec_mask >> lane & 1) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  // PublishCauses only gates the entry point's own status; modelled causes always publish.
  const uint32_t published = modelled | (PublishCauses ? causes : 0);
  if (!wave.instruction_execution_failed() && published) {
    wave.set_trapsts(wave.trapsts() | published);
    wave.raise_alu_causes(published);
  }
}

// Apply inherited FP16 unary output controls before selecting destination bytes.
template <typename Inst>
inline void execute_half_unary_sdwa(Inst &inst, Wavefront &wave, FloatUnary32Function wave32,
                                    FloatUnary64Function wave64, uint64_t flags,
                                    const Operand &destination, const Operand &source,
                                    uint64_t extra_modifiers = 0) {
  if (!wave.exec()) {
    return;
  }
  const uint64_t exec_mask = wave.exec() & wave.vgpr_write_mask();
  flags = float16_flags(wave, flags, true);
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, source, wave.exec(), 0x3);
  if (wave.instruction_execution_failed()) {
    return;
  }
  uint32_t result[64]{};
  uint32_t *d = result;
  uint32_t causes = 0;
  const uint64_t modifiers = sdwa_float_modifiers(inst) | extra_modifiers;
  const int status = wave.wf_size() == 32
                         ? wave32(flags, uint32_t(exec_mask), modifiers, d, a.data, &causes)
                         : wave64(flags, exec_mask, modifiers, d, a.data, &causes);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if ((exec_mask >> lane) & 1) {
      sdwa::write_lane(inst, wave, destination, lane, result[lane]);
    }
  }
  if (!wave.instruction_execution_failed() && causes) {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

template <typename Inst>
inline void execute_sdwa_float_binary16(Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                        FloatBinary64Function wave64, const Operand &destination,
                                        const Operand &lhs, const Operand &rhs) {
  const auto exec = wave.exec();
  if (!exec) {
    return;
  }
  RegisterAccess registers(wave);
  VectorInput32 a(registers, wave, lhs, exec);
  VectorInput32 b(registers, wave, rhs, exec);
  if (wave.instruction_execution_failed()) {
    return;
  }
  std::array<uint32_t, 64> results{};
  uint32_t *output = results.data();
  uint32_t causes = 0;
  const uint64_t flags = float16_flags(wave, wave.cu().arithmetic_flags(), true);
  const uint64_t mode = RJ_INTERNAL_ARITH_ALU_SDWA | sdwa_float_modifiers(inst);
  const int status = wave.wf_size() == 32
                         ? wave32(flags, uint32_t(exec), mode, output, a.data, b.data, &causes)
                         : wave64(flags, exec, mode, output, a.data, b.data, &causes);
  if (status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  for (uint32_t lane = 0; lane < wave.wf_size(); ++lane) {
    if (exec & (uint64_t{1} << lane)) {
      sdwa::write_lane(inst, wave, destination, lane, results[lane]);
    }
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}
} // namespace rocjitsu::amdgpu::arith
