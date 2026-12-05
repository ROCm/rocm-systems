// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/graphics/command_state.h"
#include "rocjitsu/vm/graphics/graphics_draw.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "util/log.h"

#include <algorithm>
#include <bit>
#include <format>

namespace rocjitsu::amdgpu {

util::Result CommandProcessor::flush_graphics_caches(util::DiagnosticEmitter emit_error) {
  if (flush_gpu_caches() != VmAccessOutcome::Complete)
    return emit_error.emit() << "PM4 graphics cache flush failed";
  return util::Result::success();
}

util::Result CommandProcessor::draw_pm4(util::DiagnosticEmitter emit_error,
                                        ComputeQueueRecord &queue, Pm4DispatchState &qs,
                                        uint32_t vertices, std::vector<uint32_t> indices) {
  if (!queue.commands.submissions.front().allow_dispatch)
    return emit_error.emit() << "PM4 shader dispatch forbidden on this queue";
  if (!vertices || !graphics_state(queue.commands).num_instances)
    return util::Result::success();
  if (cus_.empty())
    return emit_error.emit() << "graphics draw requires a compute unit";
  auto draw = std::make_shared<GraphicsDraw>(queue.commands, cus_[0]->config().arch, vertices,
                                             std::move(indices));
  if (!draw->error().empty())
    return emit_error.emit() << draw->error();
  if (plugin_group_->empty() &&
      std::ranges::none_of(cus_, [](const auto *cu) { return cu->debug_active(); })) {
    if (auto access = snapshot_gpu_access(queue.address_space))
      draw->enable_vertex_batching(*access);
  }
  auto dp = draw->vertex_dispatch();
  if (!draw->error().empty())
    return emit_error.emit() << draw->error();
  graphics_state(queue.commands).draw = std::move(draw);
  return dispatch_graphics_pm4(emit_error, queue, qs, std::move(dp));
}

util::Result CommandProcessor::dispatch_graphics_pm4(util::DiagnosticEmitter emit_error,
                                                     const ComputeQueueRecord &queue,
                                                     Pm4DispatchState &qs, DispatchEntry dp) {
  if (dp.vgprs_per_wf > cus_[0]->vgpr_allocation_block_size())
    return emit_error.emit() << "graphics launch exceeds available VGPRs";
  dp.kind = DispatchPacketKind::Kernel;
  dp.dispatch_id = allocate_dispatch_id();
  dp.process_id = queue.process_id;
  dp.queue_id = queue.queue_id;
  dp.sgprs_per_wf = cus_[0]->config().sgprs_per_wf;
  dp.pm4_abi = true;
  dp.drm_shader_addresses = queue.submission_queue;
  dp.pm4_failure = queue.commands.submissions.front().failure;
  dp.graphics_stage = queue.commands.graphics->draw;
  dp.address_space = queue.address_space;
  const auto &state = queue.commands;
  const uint32_t rsrc2 = state.sh_registers[state.graphics->draw->fragment_stage() ? 0xb : 0x8b];
  if (rsrc2 & 1) { // SPI_SHADER_PGM_RSRC2_PS/GS.SCRATCH_EN.
    // SPI_TMPRING_SIZE and SPI_GFX_SCRATCH_BASE share the compute descriptor
    // layout and granularity on the supported graphics targets (GFX11+).
    if (init_pm4_scratch(emit_error, dp, state.context_registers[0x1ba],
                         state.context_registers[0x1bb], state.context_registers[0x1bc])
            .failed())
      return util::Result::failure();
  }
  if (flush_graphics_caches(emit_error).failed())
    return util::Result::failure();
  util::Logger::cp("graphics dispatch pc=", std::hex, dp.kernel_entry_pc, std::dec,
                   " workgroups=", dp.total_wgs);
  KernelDispatchInfo info{};
  info.dispatch_id = dp.dispatch_id;
  info.entry_pc = dp.kernel_entry_pc;
  info.kernel_name =
      queue.commands.graphics->draw->fragment_stage() ? "PM4 fragment" : "PM4 vertex";
  info.code_target = cus_[0]->config().target;
  info.lds_size_bytes = dp.group_segment_fixed_size;
  info.wave_size = dp.kernel_wave_size;
  info.grid_size_x = dp.grid_size_x;
  info.workgroup_size_x = dp.kernel_wave_size;
  info.grid_size_y = info.grid_size_z = info.workgroup_size_y = info.workgroup_size_z = 1;
  info.workgroup_count = dp.total_wgs;
  info.wfs_per_workgroup = 1;
  info.sgprs_per_wf = dp.sgprs_per_wf;
  info.vgprs_per_wf = dp.vgprs_per_wf;
  plugin_group_->onAmdgpuDispatchPacketProcessed(info);
  ++total_dispatched_;
  qs.push_entry(std::move(dp));
  return util::Result::success();
}

util::FailureOr<std::vector<uint32_t>>
CommandProcessor::read_graphics_indices(util::DiagnosticEmitter emit_error,
                                        ComputeCommandState &state, const GpuVmAccess &memory,
                                        uint64_t base, uint32_t available, uint32_t count) {
  const auto *access = &memory;
  if (count > (1u << 20))
    return emit_error.emit() << "unsupported graphics index count";
  const uint32_t type = state.uconfig_registers[0x243] & 3;
  if (type > 2)
    return emit_error.emit() << "unsupported graphics index type";
  const uint32_t bytes = type == 0 ? 2 : type == 1 ? 4 : 1;
  const uint32_t valid = std::min(available, count);
  if (flush_graphics_caches(emit_error).failed())
    return util::Result::failure();
  std::vector<uint8_t> data(valid * bytes);
  if (!data.empty() &&
      access->read(base, std::as_writable_bytes(std::span{data})) != VmAccessOutcome::Complete)
    return emit_error.emit() << "graphics index read failed";
  std::vector<uint32_t> indices(count);
  for (uint32_t i = 0; i < valid; ++i)
    for (uint32_t b = 0; b < bytes; ++b)
      indices[i] |= uint32_t{data[i * bytes + b]} << (b * 8);
  return indices;
}

util::FailureOr<bool> CommandProcessor::advance_graphics_pm4(util::DiagnosticEmitter emit_error,
                                                             ComputeQueueRecord &queue,
                                                             Pm4DispatchState &qs,
                                                             const GpuVmAccess &memory) {
  if (!queue.commands.graphics)
    return false;
  auto &state = queue.commands;
  const auto *access = &memory;
  if (graphics_state(state).draw) {
    if (flush_graphics_caches(emit_error).failed())
      return util::Result::failure();
    const bool allow_ram_read_batching =
        plugin_group_->empty() &&
        std::ranges::none_of(cus_, [](const auto *cu) { return cu->debug_active(); });
    CpuDispatchPool *raster_pool = nullptr;
    if (dispatch_threads_ > 1 && plugin_group_->empty() &&
        (allow_ram_read_batching || !memory.supports_granted_ram_leases())) {
      if (shared_dispatch_pool_) {
        raster_pool = shared_dispatch_pool_;
      } else {
        if (!local_dispatch_pool_ || local_dispatch_pool_->thread_count() < dispatch_threads_)
          local_dispatch_pool_ = std::make_unique<CpuDispatchPool>(dispatch_threads_);
        raster_pool = local_dispatch_pool_.get();
      }
    }
    auto dp = graphics_state(state).draw->advance(*access, raster_pool, dispatch_threads_,
                                                  allow_ram_read_batching, allow_ram_read_batching);
    if (!state.graphics->draw->error().empty())
      return emit_error.emit() << state.graphics->draw->error();
    if (dp) {
      if (dispatch_graphics_pm4(emit_error, queue, qs, std::move(*dp)).failed())
        return util::Result::failure();
      return true;
    }
    graphics_state(state).occlusion_samples += graphics_state(state).draw->occlusion_samples();
    graphics_state(state).draw.reset();
  }
  return false;
}

util::FailureOr<bool>
CommandProcessor::advance_indirect_graphics_pm4(util::DiagnosticEmitter emit_error,
                                                ComputeQueueRecord &queue, Pm4DispatchState &qs,
                                                const GpuVmAccess &memory) {
  if (!queue.commands.graphics)
    return false;
  auto &state = queue.commands;
  const auto *access = &memory;
  if (graphics_state(state).indirect_draw) {
    auto &draw = *graphics_state(state).indirect_draw;
    if (draw.next == draw.count) {
      graphics_state(state).indirect_draw.reset();
      return true;
    }
    // Read each record after its predecessor retires, so shader writes to
    // subsequent indirect arguments observe the same command ordering.
    std::array<uint32_t, 5> arguments{};
    if (flush_graphics_caches(emit_error).failed())
      return util::Result::failure();
    const uint64_t offset = uint64_t{draw.next} * draw.stride;
    if (draw.arguments > UINT64_MAX - offset ||
        access->read(draw.arguments + offset, std::as_writable_bytes(std::span{arguments})) !=
            VmAccessOutcome::Complete)
      return emit_error.emit() << "PM4 indexed indirect arguments read failed";
    graphics_state(state).num_instances = arguments[1];
    state.sh_registers[draw.vertex_register] = arguments[3];
    state.sh_registers[draw.instance_register] = arguments[4];
    if (draw.first_index_register)
      state.sh_registers[*draw.first_index_register] = arguments[2];
    if (draw.draw_index_register)
      state.sh_registers[*draw.draw_index_register] = draw.next;
    ++draw.next;
    if (!arguments[0] || !arguments[1])
      return true;
    const uint32_t type = state.uconfig_registers[0x243] & 3;
    const uint32_t bytes = type == 0 ? 2 : type == 1 ? 4 : 1;
    const uint64_t first = uint64_t{arguments[2]} * bytes;
    if (graphics_state(state).index_base > UINT64_MAX - first)
      return emit_error.emit() << "PM4 indexed indirect index address overflow";
    const uint32_t available = arguments[2] < graphics_state(state).index_buffer_size
                                   ? graphics_state(state).index_buffer_size - arguments[2]
                                   : 0;
    auto indices =
        read_graphics_indices(emit_error, state, memory, graphics_state(state).index_base + first,
                              available, arguments[0]);
    if (indices.failed())
      return util::Result::failure();
    if (draw_pm4(emit_error, queue, qs, arguments[0], std::move(indices.value())).failed())
      return util::Result::failure();
    return true;
  }
  return false;
}

void CommandProcessor::reset_graphics_pm4(ComputeCommandState &state) {
  if (state.graphics) {
    state.graphics->draw.reset();
    state.graphics->indirect_draw.reset();
  }
}

util::FailureOr<bool> CommandProcessor::execute_graphics_pm4(
    util::DiagnosticEmitter emit_error, ComputeQueueRecord &queue, Pm4DispatchState &qs,
    const GpuVmAccess &memory, uint32_t opcode, std::vector<uint32_t> &words) {
  auto &state = queue.commands;
  const auto &submission = state.submissions.front();
  const auto *access = &memory;
  const auto require = [&](size_t size) -> util::Result {
    if (words.size() != size)
      return emit_error.emit() << std::format("PM4 opcode {:#x} expects {} payload words, got {}",
                                              opcode, size, words.size());
    return util::Result::success();
  };
  const auto address = [&](size_t index) {
    return uint64_t{words[index]} | (uint64_t{words[index + 1]} << 32);
  };
  switch (static_cast<Pm4Opcode>(opcode)) {
  case Pm4Opcode::EventWriteZpass:
    if (require(2).failed())
      return util::Result::failure();
    if (!submission.graphics_engine || cus_.empty() ||
        (cus_[0]->config().arch != rocjitsu::IsaFamily::Rdna3 &&
         cus_[0]->config().arch != rocjitsu::IsaFamily::Rdna3_5 &&
         cus_[0]->config().arch != rocjitsu::IsaFamily::Rdna4))
      return emit_error.emit() << "unsupported PM4 EVENT_WRITE_ZPASS engine or architecture";
    // GFX11+ also encodes PIXEL_PIPE_STAT_DUMP with just its destination.
    words.insert(words.begin(), 57u | (1u << 8));
    [[fallthrough]];
  case Pm4Opcode::EventWrite: {
    const uint32_t event = words[0] & 0x3f;
    const uint32_t event_index = (words[0] >> 8) & 15;
    if (event == 15 && event_index >= 8 && event_index <= 11) {
      if (require(3).failed())
        return util::Result::failure();
      const bool supports_streamout_query =
          !cus_.empty() && (cus_[0]->config().arch == rocjitsu::IsaFamily::Rdna3 ||
                            cus_[0]->config().arch == rocjitsu::IsaFamily::Rdna3_5);
      if (!submission.graphics_engine || !supports_streamout_query ||
          words[0] != (15 | (event_index << 8)) || (words[1] & 7))
        return emit_error.emit() << "unsupported PM4 streamout query event";
      if (flush_graphics_caches(emit_error).failed())
        return util::Result::failure();
      auto values = graphics_state(state).gs_registers->streamout_stats(event_index - 8);
      for (auto &value : values)
        value |= uint64_t{1} << 63;
      if (access->write(address(1), std::as_bytes(std::span{values})) != VmAccessOutcome::Complete)
        return emit_error.emit() << "PM4 streamout query write failed";
      break;
    }
    if (submission.graphics_engine && event == 57) {
      // PIXEL_PIPE_STAT_DUMP writes enabled occlusion counter instances.
      if (require(3).failed())
        return util::Result::failure();
      if (words[0] != (57u | (1u << 8)) || (words[1] & 7) ||
          graphics_state(state).unsupported_pixel_counter_mode ||
          !graphics_state(state).pixel_counter_instances)
        return emit_error.emit() << "unsupported PM4 occlusion query event";
      if (flush_graphics_caches(emit_error).failed())
        return util::Result::failure();
      const uint64_t mask = graphics_state(state).pixel_counter_instances;
      if (address(1) > UINT64_MAX - 16 * std::bit_width(mask))
        return emit_error.emit() << "PM4 occlusion query address overflow";
      for (int instance = 0; instance < std::bit_width(mask); ++instance) {
        if (!(mask & (uint64_t{1} << instance)))
          continue;
        // The rasterizer has one logical sample counter. Publish its sum
        // in the first enabled instance and valid zeroes in the others.
        const uint64_t value =
            (uint64_t{1} << 63) |
            (instance == std::countr_zero(mask) ? graphics_state(state).occlusion_samples : 0);
        if (access->write(address(1) + 16 * instance, std::as_bytes(std::span{&value, 1})) !=
            VmAccessOutcome::Complete)
          return emit_error.emit() << "PM4 occlusion query write failed";
      }
      break;
    }
    if (submission.graphics_engine && event == 56) {
      // PIXEL_PIPE_STAT_CONTROL configures graphics counters, not a memory write.
      if (require(3).failed())
        return util::Result::failure();
      // Mesa's ordinary preamble selects counter 0 and a 128-bit stride.
      // Instance-enable bits do not mean an occlusion query is active.
      graphics_state(state).unsupported_pixel_counter_mode =
          words[0] != (56u | (1u << 8)) || (words[1] & 0x7ffu) != (2u << 9);
      graphics_state(state).pixel_counter_instances = (uint64_t{words[2]} << 21) | (words[1] >> 11);
      break;
    }
    if (event == 23 || event == 24) {
      if (require(1).failed())
        return util::Result::failure();
      graphics_state(state).performance_counters_active = event == 23;
      if (flush_graphics_caches(emit_error).failed())
        return util::Result::failure();
      break;
    }
    return false;
  }
  case Pm4Opcode::NumInstances:
    if (require(1).failed())
      return util::Result::failure();
    if (!submission.graphics_engine)
      return emit_error.emit() << "NUM_INSTANCES on compute engine";
    graphics_state(state).num_instances = words[0];
    break;
  case Pm4Opcode::DrawIndexAuto:
    if (require(2).failed())
      return util::Result::failure();
    if (!submission.graphics_engine || words[1] != 2)
      return emit_error.emit() << "unsupported DRAW_INDEX_AUTO initiator";
    if (draw_pm4(emit_error, queue, qs, words[0]).failed())
      return util::Result::failure();
    break;
  case Pm4Opcode::IndexBase:
    if (require(2).failed())
      return util::Result::failure();
    if (!submission.graphics_engine || (words[0] & 1))
      return emit_error.emit() << "unsupported INDEX_BASE packet";
    graphics_state(state).index_base = address(0);
    break;
  case Pm4Opcode::IndexBufferSize:
    if (require(1).failed())
      return util::Result::failure();
    if (!submission.graphics_engine)
      return emit_error.emit() << "INDEX_BUFFER_SIZE on compute engine";
    graphics_state(state).index_buffer_size = words[0];
    break;
  case Pm4Opcode::DrawIndexIndirect:
  case Pm4Opcode::DrawIndexIndirectMulti: {
    const bool multi = opcode == uint32_t(Pm4Opcode::DrawIndexIndirectMulti);
    if (require(multi ? 9 : 4).failed())
      return util::Result::failure();
    if (!submission.graphics_engine || words.back() || (words[0] & 3) ||
        (words[2] & (multi ? 0xffff0000u : 0xefff0000u)) ||
        (multi && ((words[3] & ~0xf000ffffu) || (words[7] & 3))))
      return emit_error.emit() << "unsupported indexed indirect draw packet";
    GraphicsCommandState::IndirectDraw draw;
    if (state.indirect_base > UINT64_MAX - words[0])
      return emit_error.emit() << "PM4 indexed indirect argument address overflow";
    draw.arguments = state.indirect_base + words[0];
    draw.vertex_register = words[1] & 0xffff;
    draw.instance_register = words[2] & 0xffff;
    draw.count = multi ? words[4] : 1;
    draw.stride = multi ? words[7] : 20;
    if ((multi ? words[3] : words[2]) & (1u << 28))
      draw.first_index_register = words[1] >> 16;
    else if (words[1] >> 16)
      return emit_error.emit() << "unsupported indexed indirect first-index register";
    if (multi && (words[3] & (1u << 31)))
      draw.draw_index_register = words[3] & 0xffff;
    if (draw.vertex_register >= state.sh_registers.size() ||
        draw.instance_register >= state.sh_registers.size() ||
        (draw.first_index_register && *draw.first_index_register >= state.sh_registers.size()) ||
        (draw.draw_index_register && *draw.draw_index_register >= state.sh_registers.size()))
      return emit_error.emit() << "indexed indirect draw register outside SH aperture";
    if (multi && (words[3] & (1u << 30))) {
      uint32_t count = 0;
      if (flush_graphics_caches(emit_error).failed())
        return util::Result::failure();
      if ((words[5] & 3) ||
          access->read(address(5), std::as_writable_bytes(std::span{&count, 1})) !=
              VmAccessOutcome::Complete)
        return emit_error.emit() << "PM4 indexed indirect count read failed";
      draw.count = std::min(draw.count, count);
    }
    if (draw.count > (1u << 20))
      return emit_error.emit() << "indexed indirect draw count exceeds simulator limit";
    graphics_state(state).indirect_draw = draw;
    break;
  }
  case Pm4Opcode::DrawIndex2: {
    if (require(5).failed())
      return util::Result::failure();
    if (!submission.graphics_engine || words[4])
      return emit_error.emit() << "unsupported DRAW_INDEX_2 initiator";
    auto indices = read_graphics_indices(emit_error, state, memory, address(1), words[0], words[3]);
    if (indices.failed())
      return util::Result::failure();
    if (draw_pm4(emit_error, queue, qs, words[3], std::move(indices.value())).failed())
      return util::Result::failure();
    break;
  }
  default:
    return false;
  }
  return true;
}

} // namespace rocjitsu::amdgpu
