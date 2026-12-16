// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rj_arith/detail/rj_arith_common.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_cause_model.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_float_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace rocjitsu::amdgpu::arith {

enum class DivisionOperation { Scale, Fmas, Fixup };

// SCALE writes SDST after its vector result. preserve_inactive_condition keeps
// masked-off bits from pre-instruction VCC; otherwise they are cleared.
// FMAS consumes pre-instruction VCC. FMAS/FIXUP optionally accumulate
// architectural exception state. All sources are acquired before any destination is written.
template <unsigned Width, DivisionOperation Op, typename Wave32, typename Wave64,
          typename CommitCondition = std::nullptr_t>
inline void execute_division(Wavefront &wave, Wave32 wave32, Wave64 wave64, uint64_t flags,
                             uint64_t modifiers, const Operand &destination, const Operand &lhs,
                             const Operand &rhs, const Operand &third, bool rdna3,
                             CommitCondition commit_condition = nullptr,
                             bool preserve_inactive_condition = false) {
  const uint64_t exec_mask = wave.exec();
  const uint64_t write_mask = exec_mask & wave.vgpr_write_mask();
  const uint64_t old_condition = wave.vcc();
  flags = Width == 64 ? float16_f64_flags(wave, flags, rdna3) : float32_flags(wave, flags, rdna3);
  if (!exec_mask) {
    if constexpr (Op == DivisionOperation::Scale) {
      uint32_t narrow_condition = 0;
      uint64_t condition = 0;
      const int error =
          wave.wf_size() == 32
              ? wave32(flags, 0, modifiers, nullptr, &narrow_condition, nullptr, nullptr, nullptr)
              : wave64(flags, 0, modifiers, nullptr, &condition, nullptr, nullptr, nullptr);
      if (error != RJ_INTERNAL_ARITH_SUCCESS) {
        wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      } else {
        commit_condition(preserve_inactive_condition ? old_condition
                         : wave.wf_size() == 32      ? narrow_condition
                                                     : condition);
      }
    }
    return;
  }
  RegisterAccess registers(wave);
  using Input = std::conditional_t<Width == 64, VectorInput64, VectorInput32>;
  Input a(registers, wave, lhs, exec_mask), b(registers, wave, rhs, exec_mask),
      c(registers, wave, third, exec_mask);
  uint64_t condition = 0;
  uint32_t causes = 0;
  if constexpr (Op == DivisionOperation::Fixup) {
    causes = model_alu_causes<Width>(wave, exec_mask, flags, modifiers, a.operand(), b.operand(),
                                     c.operand());
  } else if constexpr (Op == DivisionOperation::Fmas) {
    causes = model_alu_div_fmas_causes<Width>(wave, exec_mask, flags, modifiers, a.operand(),
                                              b.operand(), c.operand(), old_condition);
  }
  const auto invoke = [&](auto output, uint64_t write_mask) {
    if constexpr (Op == DivisionOperation::Scale) {
      if (wave.wf_size() == 32) {
        uint32_t narrow_condition = 0;
        const int error = wave32(flags, uint32_t(write_mask), modifiers, output, &narrow_condition,
                                 a.operand(), b.operand(), c.operand());
        condition = narrow_condition;
        return error;
      }
      return wave64(flags, write_mask, modifiers, output, &condition, a.operand(), b.operand(),
                    c.operand());
    } else {
      uint32_t *state = &causes;
      if constexpr (Op == DivisionOperation::Fixup) {
        return wave.wf_size() == 32 ? wave32(flags, uint32_t(write_mask), modifiers, output,
                                             a.operand(), b.operand(), c.operand(), state)
                                    : wave64(flags, write_mask, modifiers, output, a.operand(),
                                             b.operand(), c.operand(), state);
      } else {
        return wave.wf_size() == 32
                   ? wave32(flags, uint32_t(write_mask), modifiers, output, a.operand(),
                            b.operand(), c.operand(), uint32_t(old_condition), state)
                   : wave64(flags, write_mask, modifiers, output, a.operand(), b.operand(),
                            c.operand(), old_condition, state);
      }
    }
  };
  bool success;
  if (write_mask != exec_mask) {
    // DPP masks VGPR stores, but SDST and FP status still cover every EXEC lane.
    std::array<std::array<uint32_t, 64>, Width / 32> result;
    std::array<uint32_t *, Width / 32> d;
    for (unsigned reg = 0; reg < Width / 32; ++reg) {
      d[reg] = result[reg].data();
    }
    auto staged = [&] {
      if constexpr (Width == 64) {
        return d.data();
      } else {
        return d[0];
      }
    };
    success = !wave.instruction_execution_failed() &&
              invoke(staged(), exec_mask) == RJ_INTERNAL_ARITH_SUCCESS;
    if (!success) {
      wave.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    } else if (write_mask) {
      auto publish = [&](uint32_t *const *output, uint64_t lanes) {
        for (unsigned reg = 0; reg < Width / 32; ++reg) {
          for (unsigned lane = 0; lane < wave.wf_size(); ++lane) {
            if ((lanes >> lane) & 1) {
              output[reg][lane] = result[reg][lane];
            }
          }
        }
        return RJ_INTERNAL_ARITH_SUCCESS;
      };
      if constexpr (Width == 64) {
        success = write_vector64_result(wave, registers, destination, write_mask, publish);
      } else {
        success = write_vector32_result(
            wave, registers, destination, write_mask,
            [&](uint32_t *word, uint64_t lanes) { return publish(&word, lanes); });
      }
    }
  } else if constexpr (Width == 64) {
    success = write_vector64_result(wave, registers, destination, write_mask, invoke);
  } else {
    success = write_vector32_result(wave, registers, destination, write_mask, invoke);
  }
  if (!success) {
    return;
  }
  if constexpr (Op == DivisionOperation::Scale) {
    commit_condition(condition | (preserve_inactive_condition ? old_condition & ~exec_mask : 0));
  } else {
    wave.set_trapsts(wave.trapsts() | causes);
    wave.raise_alu_causes(causes);
  }
}

} // namespace rocjitsu::amdgpu::arith
