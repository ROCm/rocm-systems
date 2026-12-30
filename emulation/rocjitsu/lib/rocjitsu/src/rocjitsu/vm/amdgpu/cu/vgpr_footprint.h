// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vgpr_footprint.h
/// @brief Physical VGPR ranges that an issuing instruction reads and writes.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <optional>
#include <vector>

namespace rocjitsu::amdgpu {

/// @brief Visit each VGPR range the instruction accesses as `visit(RegisterRef, bool write)`.
/// @details Call before execution. Ranges are relative to the wave's allocation, after its
/// current VGPR-MSB banks and, for relative moves, M0. Memory results use the words they write.
template <typename Visit>
void for_each_vgpr_access(const Instruction &inst, Wavefront &wf, Visit &&visit) {
  const RegisterAccess registers(wf);
  const auto emit = [&](std::optional<RegisterRef> reg, bool write) {
    if (reg && reg->cls == RegClass::VGPR && reg->width) {
      visit(*reg, write);
    }
  };
  const auto source = [&](const rocjitsu::Operand *op) {
    return op ? registers.source_register(*op) : std::nullopt;
  };
  const auto destination = [&](const rocjitsu::Operand *op) -> std::optional<RegisterRef> {
    if (!op) {
      return std::nullopt;
    }
    return inst.is_memory_op() ? registers.memory_destination_register(inst, *op)
                               : registers.destination_register(*op);
  };
  if (inst.flags() & (RELATIVE_VGPR_SOURCE | RELATIVE_VGPR_DESTINATION)) {
    const Operation operation = inst.amdgpu_operation();
    const bool swap = operation == Operation::V_SWAPREL_B32;
    const bool split = swap || operation == Operation::V_MOVRELSD_2_B32;
    const auto relative = [&](const rocjitsu::Operand *op,
                              uint32_t offset) -> std::optional<RegisterRef> {
      const auto reg = op ? op->to_register_ref() : std::nullopt;
      if (!reg || reg->cls != RegClass::VGPR) {
        return std::nullopt;
      }
      const uint32_t base = reg->index + (wf.vgpr_msb_for_role(op->vgpr_msb_role()) << 8);
      const auto index = relative_vgpr_index(base, offset, op->vgpr_count(), wf.vgpr_alloc().count,
                                             wf.cu().arch());
      if (!index) {
        return std::nullopt;
      }
      return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(*index),
                         static_cast<uint8_t>(op->vgpr_count())};
    };
    const auto *from = swap ? inst.dst_operand(1) : inst.src_operand(0);
    const auto *to = inst.dst_operand(0);
    const uint32_t m0 = wf.m0();
    const auto read = (inst.flags() & RELATIVE_VGPR_SOURCE)
                          ? relative(from, split ? m0 & 0x3ffu : m0)
                          : source(from);
    const auto written = (inst.flags() & RELATIVE_VGPR_DESTINATION)
                             ? relative(to, split ? (m0 >> 16) & 0x3ffu : m0)
                             : destination(to);
    emit(read, false);
    emit(written, true);
    if (swap) {
      emit(written, false);
      emit(read, true);
    }
    return;
  }
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    if (inst.tracks_explicit_source(static_cast<uint8_t>(i))) {
      emit(source(inst.src_operand(i)), false);
    }
  }
  std::vector<const rocjitsu::Operand *> implicit;
  inst.implicit_use_operands(implicit);
  for (const auto *op : implicit) {
    emit(source(op), false);
  }
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    emit(destination(inst.dst_operand(i)), true);
  }
}

} // namespace rocjitsu::amdgpu
