// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_dual.h"
#include "rj_arith/detail/rj_arith_register.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <array>
#include <cstdint>

namespace rocjitsu::amdgpu::arith {

inline bool commit_dual_word(RegisterAccess &registers, const Operand &destination,
                             uint32_t write_mask, const uint32_t *result) {
  auto output = registers.write_operand(destination, write_mask);
  if (output.copy_from(0, result, 32, write_mask).failed()) {
    return false;
  }

  return true;
}

// Two moves of inline zero have identical inputs and status. Evaluate once,
// then commit the same result in slot order. No source registers are read.
inline void execute_dual_zero_moves(Wavefront &wave, const Operand &x, const Operand &y) {
  const uint32_t exec = wave.exec();
  if (!exec || wave.instruction_execution_failed()) {
    return;
  }
  alignas(64) static constexpr std::array<uint32_t, 32> zero{};
  alignas(64) std::array<uint32_t, 32> result{};
  const uint32_t *src = zero.data();
  uint32_t *dst = result.data();
  if (rj_internal_arith_v_dual_mov_b32_w32(wave.cu().arithmetic_flags(), exec, 0, dst, src) !=
      RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return;
  }
  RegisterAccess registers(wave);
  const uint32_t write_mask = exec & wave.vgpr_write_mask();
  if (commit_dual_word(registers, x, write_mask, dst)) {
    commit_dual_word(registers, y, write_mask, dst);
  }
}

// A MOV/MOV pair on private VGPRs has the same lane-wise semantics as MOV_B64.
// The pair API validates once and supports whole-register aliases in either direction.
template <typename OperandT>
inline bool try_dual_vgpr_moves(Wavefront &wave, const OperandT &dst_x, const OperandT &dst_y,
                                const OperandT &src_x, const OperandT &src_y) {
  const uint32_t exec = wave.exec();
  if (!exec || wave.instruction_execution_failed()) {
    return false;
  }
  const auto status = RegisterAccess(wave).try_bulk_write_pair(
      dst_x, dst_y, src_x, src_y, exec,
      [&](uint32_t *const *dst, const uint32_t *const *src, uint64_t mask) {
        return rj_internal_arith_v_mov_b64_w32(wave.cu().arithmetic_flags(), uint32_t(mask), 0, dst,
                                               src);
      });
  if (status && *status != RJ_INTERNAL_ARITH_SUCCESS) {
    wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
  }
  return status.has_value();
}

// Both slots read pre-instruction storage. Only a successful pair commits
// destinations and optional state; a rejected second slot cannot expose the
// first slot's writes or write observations. Overlapping destinations commit X
// then Y, matching the instruction's existing execution order.
template <int ResultWords = 1, typename Slot, typename Invoke>
inline void execute_dual_pair(Wavefront &wave, const Slot &x, const Slot &y, Invoke invoke) {
  const uint32_t exec_mask = wave.exec();
  const uint32_t write_mask = exec_mask & wave.vgpr_write_mask();
  if (!wave.exec()) {
    return;
  }
  RegisterAccess registers(wave);
  static_assert(ResultWords == 1 || ResultWords == 2);
  std::array<uint32_t, 32 * ResultWords> x_result{}, y_result{};
  uint32_t causes = 0;
  if (invoke(x, registers, exec_mask, x_result.data(), &causes) != RJ_INTERNAL_ARITH_SUCCESS ||
      invoke(y, registers, exec_mask, y_result.data(), &causes) != RJ_INTERNAL_ARITH_SUCCESS) {
    if (!wave.instruction_execution_failed()) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    }
    return;
  }
  if (wave.instruction_execution_failed()) {
    return;
  }
  // Keep FP64 results as two word arrays through observer-aware publication;
  // packing them into CPU blocks would only require splitting them again.
  auto commit = [&](const Slot &slot, const auto &result) {
    if constexpr (ResultWords == 2) {
      if (slot.dst->size_bits() == 64) {
        auto output = registers.write_operand_pair32(*slot.dst, write_mask);
        if (output.copy_from(0, result.data(), result.data() + 32, 32, write_mask).failed()) {
          return false;
        }

        return true;
      }
    }
    return commit_dual_word(registers, *slot.dst, write_mask, result.data());
  };
  if (!commit(x, x_result) || !commit(y, y_result)) {
    return;
  }
  wave.set_trapsts(wave.trapsts() | causes);
  wave.raise_alu_causes(causes);
}

} // namespace rocjitsu::amdgpu::arith
