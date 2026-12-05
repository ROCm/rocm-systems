// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/mem_state.h"
#include "rocjitsu/vm/amdgpu/register_access.h"
#include "rocjitsu/vm/amdgpu/wavefront.h"
#include "rocjitsu/vm/graphics/graphics_stage.h"

#include <bit>
#include <cstring>

namespace rocjitsu::amdgpu {

std::shared_ptr<GsRegisters> Wavefront::graphics_gs_registers() const {
  return graphics_stage_ ? graphics_stage_->gs_registers() : nullptr;
}

bool Wavefront::allocate_graphics_exports(uint32_t vertices, uint32_t primitives) {
  return graphics_stage_ && graphics_stage_->allocate_exports(*this, vertices, primitives);
}

void Wavefront::export_graphics(uint32_t target, uint32_t mask,
                                const std::array<uint32_t, 4> &sources, bool row) {
  if (status_raw() & (1u << 18))
    return;
  if (!exec()) {
    if (graphics_stage_)
      graphics_stage_->export_mask(*this, 0);
    return;
  }
  if (!graphics_stage_ || row) {
    report_instruction_execution_error(InstructionExecutionError::UnimplementedInstruction);
    return;
  }
  for (uint32_t component = 0; component < 4; ++component)
    if ((mask & (1u << component)) && sources[component] >= num_vgprs()) {
      report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
      return;
    }
  RegisterAccess regs(*this);
  graphics_stage_->export_mask(*this, exec());
  if (graphics_stage_->try_export_lanes(*this, target, mask, sources))
    return;
  for (uint32_t lane = 0; lane < wf_size(); ++lane) {
    if (!(exec() & (uint64_t{1} << lane)))
      continue;
    std::array<uint32_t, 4> values{};
    for (uint32_t component = 0; component < 4; ++component)
      if (mask & (1u << component))
        values[component] = regs.read_vgpr(vgpr_alloc().base + sources[component], lane);
    graphics_stage_->export_lane(*this, lane, target, mask, values);
  }
}

} // namespace rocjitsu::amdgpu
