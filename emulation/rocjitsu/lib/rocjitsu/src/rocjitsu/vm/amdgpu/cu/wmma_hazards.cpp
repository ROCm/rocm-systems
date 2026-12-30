// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/wmma_hazards.h"

#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <cassert>
#include <optional>
#include <vector>

namespace rocjitsu::amdgpu {

void WmmaHazardTracker::issue(const Instruction &inst, Wavefront &wf, void *context,
                              Reporter report) {
  const auto arch = wf.cu().arch();
  if (inst.is_waitcnt()) {
    // VA_VDST counts VALU instructions, including XDL WMMAs, whose results are
    // not yet written. A WMMA that has written D has finished reading A and B.
    if (live_) {
      const auto fields = WaitCounterPolicy::explicit_wait_fields(inst, arch);
      if (fields.succeeded() && fields.value() &&
          (*fields.value())[static_cast<size_t>(WaitCounterKind::VaVdst)] == 0u) {
        live_ = 0;
      }
    }
    return;
  }
  if (!(inst.flags() & VALU) || inst.is_memory_op()) {
    return;
  }
  const auto rule = gfx1250_wmma_hazard_rule(inst);
  if (!rule && !live_) {
    return;
  }
  const bool matrix = rule.has_value();
  const Operation operation = inst.amdgpu_operation();
  // A VALU skipped for an empty EXEC mask neither accesses its registers nor
  // reliably occupies an issue slot.
  const bool active = matrix || wf.exec() != 0 || (inst.flags() & IGNORES_EXEC) ||
                      operation == Operation::V_NOP || operation == Operation::V_READLANE_B32 ||
                      operation == Operation::V_WRITELANE_B32;
  const RegisterAccess registers(wf);
  const auto vgprs = [](std::optional<RegisterRef> reg) -> Span {
    if (!reg || reg->cls != RegClass::VGPR) {
      return {};
    }
    return {reg->index, reg->width};
  };
  const auto source = [&](const rocjitsu::Operand *op) {
    return op ? vgprs(registers.source_register(*op)) : Span{};
  };
  const auto destination = [&](const rocjitsu::Operand *op) {
    return op ? vgprs(registers.destination_register(*op)) : Span{};
  };

  if (live_ && active) {
    const auto check = [&](Span access, bool write) {
      if (!access.count) {
        return;
      }
      for (size_t i = 0; i < live_; ++i) {
        auto &producer = producers_[i];
        const uint8_t required = matrix ? producer.rule.matrix_slots : producer.rule.valu_slots;
        if (producer.reported || producer.intervening >= required) {
          continue;
        }
        // Reads conflict with D. VALU writes also conflict with every source.
        for (const auto role : {Operand::D, Operand::A, Operand::B, Operand::Index}) {
          const Span target = producer.operands[static_cast<size_t>(role)];
          if ((role != Operand::D && !write) || !target.overlaps(access)) {
            continue;
          }
          const auto first = std::max(target.first, access.first);
          const auto end = std::min(target.first + target.count, access.first + access.count);
          producer.reported = true;
          report(context,
                 {producer.pc, wf.pc,
                  RegisterRef{RegClass::VGPR, first, static_cast<uint8_t>(end - first)}, role,
                  write, matrix, producer.intervening, required, producer.rule.producer});
          break;
        }
      }
    };
    if (matrix) {
      // The table constrains only A, B and the SWMMAC index of a later XDL
      // instruction, not its C or D.
      const int sources = is_swmmac(inst) ? 3 : 2;
      for (int i = 0; i < sources; ++i) {
        check(source(inst.src_operand(i)), false);
      }
    } else if (inst.flags() & (RELATIVE_VGPR_SOURCE | RELATIVE_VGPR_DESTINATION)) {
      const bool swap = operation == Operation::V_SWAPREL_B32;
      const bool split = swap || operation == Operation::V_MOVRELSD_2_B32;
      const auto relative = [&](const rocjitsu::Operand &op, uint32_t offset) -> Span {
        const auto reg = op.to_register_ref();
        if (!reg || reg->cls != RegClass::VGPR) {
          return {};
        }
        const uint32_t base = reg->index + (wf.vgpr_msb_for_role(op.vgpr_msb_role()) << 8);
        const auto index =
            relative_vgpr_index(base, offset, op.vgpr_count(), wf.vgpr_alloc().count, arch);
        return index ? Span{static_cast<uint16_t>(*index), static_cast<uint16_t>(op.vgpr_count())}
                     : Span{};
      };
      const auto *from = swap ? inst.dst_operand(1) : inst.src_operand(0);
      const auto *to = inst.dst_operand(0);
      const uint32_t m0 = wf.m0();
      const Span read = (inst.flags() & RELATIVE_VGPR_SOURCE)
                            ? relative(*from, split ? m0 & 0x3ffu : m0)
                            : source(from);
      const Span written = (inst.flags() & RELATIVE_VGPR_DESTINATION)
                               ? relative(*to, split ? (m0 >> 16) & 0x3ffu : m0)
                               : destination(to);
      check(read, false);
      check(written, true);
      if (swap) {
        check(written, false);
        check(read, true);
      }
    } else {
      for (int i = 0; i < inst.num_src_operands(); ++i) {
        if (inst.tracks_explicit_source(static_cast<uint8_t>(i))) {
          check(source(inst.src_operand(i)), false);
        }
      }
      std::vector<const rocjitsu::Operand *> implicit;
      inst.implicit_use_operands(implicit);
      for (const auto *op : implicit) {
        check(source(op), false);
      }
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        check(destination(inst.dst_operand(i)), true);
      }
    }
  }

  if (active) {
    size_t kept = 0;
    for (size_t i = 0; i < live_; ++i) {
      auto producer = producers_[i];
      ++producer.intervening;
      if (producer.intervening < std::max(producer.rule.valu_slots, producer.rule.matrix_slots)) {
        producers_[kept++] = producer;
      }
    }
    live_ = static_cast<uint8_t>(kept);
  }
  if (matrix) {
    assert(live_ < kCapacity);
    auto &producer = producers_[live_++];
    producer = {};
    producer.pc = wf.pc;
    producer.rule = *rule;
    producer.operands[static_cast<size_t>(Operand::D)] = destination(inst.dst_operand(0));
    producer.operands[static_cast<size_t>(Operand::A)] = source(inst.src_operand(0));
    producer.operands[static_cast<size_t>(Operand::B)] = source(inst.src_operand(1));
    if (is_swmmac(inst)) {
      producer.operands[static_cast<size_t>(Operand::Index)] = source(inst.src_operand(2));
    }
  }
}

} // namespace rocjitsu::amdgpu
