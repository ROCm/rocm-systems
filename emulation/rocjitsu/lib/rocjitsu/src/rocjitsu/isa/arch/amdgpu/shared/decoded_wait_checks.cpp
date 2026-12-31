// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/decoder.h"

#include "rocjitsu/isa/arch/amdgpu/shared/direct_scalar_accesses.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_static_resolve.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace rocjitsu {

static Instruction::ImmediateWait single_memory_wait(const Instruction &inst, IsaFamily arch) {
  using amdgpu::WaitCounterKind;
  using amdgpu::WaitCounterPolicy;
  if (WaitCounterPolicy::relative_wait_operand(inst, arch)) {
    return {};
  }
  const auto fields = WaitCounterPolicy::explicit_wait_fields(inst, arch);
  if (fields.failed() || !fields.value()) {
    return {};
  }
  Instruction::ImmediateWait wait;
  for (std::size_t index = 0; index < fields.value()->size(); ++index) {
    if (const auto threshold = (*fields.value())[index]) {
      const auto counter = static_cast<WaitCounterKind>(index);
      // Keep multiple thresholds and ALU dependencies on the regular path.
      if (wait.known() || *threshold >= UINT8_MAX || counter >= WaitCounterKind::VmVsrc) {
        return {};
      }
      wait = {counter, static_cast<uint8_t>(*threshold)};
    }
  }
  return wait;
}

void Decoder::identify_wait_checks(Instruction &inst) {
  const auto arch = static_cast<IsaFamily>(inst.builtin_operand_family_);
  if (inst.is_waitcnt()) {
    inst.immediate_wait_ = single_memory_wait(inst, arch);
    return;
  }

  // For same-file accesses, a single short range can rule out every listed
  // dependency without revisiting the operand objects on repeated execution.
  if (!(inst.flags() & EXPLICIT_REGISTER_ACCESSES) && !amdgpu::direct_scalar_accesses(inst, arch)) {
    return;
  }
  const bool scalar = inst.flags() & SALU;
  if (!scalar && !(inst.flags() & (DIRECT_REGISTER_ACCESSES | EXPLICIT_REGISTER_ACCESSES))) {
    return;
  }
  unsigned first = UINT8_MAX, end = 0;
  const auto include = [&](unsigned base, unsigned width) {
    first = std::min(base, first);
    end = std::max(base + width, end);
    return end <= UINT8_MAX + 1u && end - first <= Instruction::AluOperandSpan::kMaxWidth;
  };
  const auto cover = [&](const Operand &op) {
    if (const auto reg = op.decoded_vgpr()) {
      return !scalar && include(reg->index, reg->width);
    }
    if (op.is_fieldless()) {
      return !op.is_vgpr();
    }
    const auto encoding = op.decoded_scalar_encoding();
    if (encoding == Operand::ScalarEncoding::Immediate) {
      return true;
    }
    const int selector = op.encoding_value();
    if (static_cast<unsigned>(selector) <= amdgpu::kScalarSgprSelectorLast) {
      return scalar && include(selector, std::max(1, (op.size_bits() + 31) / 32));
    }
    return encoding == Operand::ScalarEncoding::Selector &&
           amdgpu::resolve_src_scalar_statically(selector).has_value();
  };
  for (int index = 0; index < inst.num_src_operands(); ++index) {
    const auto *operand = inst.src_operand(index);
    if (!operand || !cover(*operand)) {
      return;
    }
  }
  for (int index = 0; index < inst.num_dst_operands(); ++index) {
    const auto *operand = inst.dst_operand(index);
    if (!operand || !cover(*operand)) {
      return;
    }
  }
  inst.alu_span_.first = end ? static_cast<uint8_t>(first) : 0;
  inst.alu_span_.width = end ? static_cast<uint8_t>(end - first) : 0;
}

} // namespace rocjitsu
