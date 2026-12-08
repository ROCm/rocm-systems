// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/trace/plugin.h"

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/indexed_ds_bounds.h"
#include "rocjitsu/vm/amdgpu/lds.h"
#include "rocjitsu/vm/amdgpu/mem_state.h"
#include "rocjitsu/vm/plugins/interval_set.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"

#include "flatbuffers/flexbuffers.h"
#include "flatbuffers/idl.h"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <memory>
#include <utility>

namespace rocjitsu::plugins {
namespace {

bool trace_id(flexbuffers::Reference id) {
  return id.IsIntOrUint() && (!id.IsInt() || id.AsInt64() >= 0) &&
         id.AsUInt64() <= std::numeric_limits<uint32_t>::max();
}

const char *direction(const amdgpu::MemoryAccessObservation &access) {
  return access.atomic_op != amdgpu::AtomicOp::NONE ? "read_write"
         : access.is_load                           ? "read"
                                                    : "write";
}

std::string format_lane_addresses(std::span<const uint64_t> addresses, uint64_t lanes) {
  std::string output = "[";
  for (; lanes; lanes &= lanes - 1) {
    const unsigned lane = std::countr_zero(lanes);
    if (lane < addresses.size()) {
      if (output.size() > 1) {
        output += ',';
      }
      output += std::format("{}:{:#x}", lane, addresses[lane]);
    }
  }
  output += ']';
  return output;
}

void append_lds(IntervalSet &ranges, uint64_t address, uint64_t bytes) {
  if (bytes && address + bytes <= uint64_t{std::numeric_limits<int>::max()}) {
    ranges.append(static_cast<int>(address), static_cast<int>(address + bytes));
  }
}

void collect_ds_ranges(const amdgpu::MemoryAccessObservation &access,
                       const amdgpu::VectorMemState &data, const amdgpu::Wavefront &wave,
                       IntervalSet &primary, IntervalSet &src2) {
  const auto arch = wave.cu().arch();
  if (amdgpu::cdna1_ds_atomic_nullified(data, arch, wave.vgpr_alloc())) {
    return;
  }
  const bool flat = access.decoded_space == amdgpu::DecodedMemorySpace::FLAT;
  const uint64_t lanes = flat ? access.flat_local_lane_mask & ~access.flat_local_oob_lane_mask
                              : access.request_lane_mask;
  const bool native_ds =
      !flat && !data.lds_stack_inputs && (arch == IsaFamily::Rdna4 || arch == IsaFamily::Cdna5);
  const uint32_t granule = data.atomic_op != amdgpu::AtomicOp::NONE
                               ? static_cast<uint32_t>(access.bytes_per_lane())
                           : native_ds ? (access.is_load ? std::min(data.elem_size, 4u) : 1u)
                                       : data.elem_size;
  const auto bounds =
      amdgpu::indexed_ds_access_bounds(data, arch, wave.lds_base(), wave.lds_size());
  const auto whole_backing =
      amdgpu::LdsAllocationRange{0, static_cast<uint64_t>(wave.lds().size_bytes())};
  const auto allocation = access.lds_allocation.value_or(whole_backing);
  const auto append = [&](IntervalSet &ranges, std::span<const uint64_t> addresses,
                          uint64_t active) {
    for (; active; active &= active - 1) {
      const unsigned lane = std::countr_zero(active);
      const uint64_t address = addresses[lane];
      if (!bounds || bounds->contains(address)) {
        append_lds(ranges, address,
                   allocation.retained_bytes(address, access.bytes_per_lane(), granule));
      }
    }
  };
  append(primary, access.addresses, lanes & ~data.ds_oob_lane_mask);
  if (!access.secondary_addresses.empty()) {
    append(data.ds_src2 ? src2 : primary, access.secondary_addresses,
           lanes & ~data.ds2_oob_lane_mask);
  }
}

void collect_copy_ranges(const amdgpu::MemoryAccessObservation &access,
                         const amdgpu::VectorMemState &data, const amdgpu::Wavefront &wave,
                         IntervalSet &ranges) {
  if (data.lds_dst) {
    if (data.cluster_multicast && data.cluster_mcast_mask && wave.cluster_size() > 1 &&
        !(data.cluster_mcast_mask & amdgpu::cluster_multicast_rank_mask(wave.cluster_rank()))) {
      return;
    }
    const auto bytes = data.buffer_components
                           ? 4u * data.destination_vgpr_count()
                           : data.num_elems * (data.lds_dword_extend ? 4u : data.elem_size);
    for (uint64_t lanes = amdgpu::lds_destination_write_mask(data, wave.cu().arch()); lanes;
         lanes &= lanes - 1) {
      const unsigned lane = std::countr_zero(lanes);
      const uint64_t address =
          data.lds_per_lane_addr ? data.per_lane_lds_addr[lane] : data.lds_base + lane * bytes;
      append_lds(
          ranges, address,
          amdgpu::whole_element_bytes_in_range(address, bytes, bytes, wave.lds().size_bytes()));
    }
    return;
  }
  const auto whole_backing =
      amdgpu::LdsAllocationRange{0, static_cast<uint64_t>(wave.lds().size_bytes())};
  const auto allocation = access.lds_allocation.value_or(whole_backing);
  for (uint64_t lanes = access.request_lane_mask; lanes; lanes &= lanes - 1) {
    const unsigned lane = std::countr_zero(lanes);
    const uint64_t address = access.lds_source_addresses[lane];
    const uint32_t bytes = data.lds_src ? data.per_lane_lds_src_bytes[lane]
                                        : static_cast<uint32_t>(access.bytes_per_lane());
    append_lds(ranges, address,
               allocation.retained_bytes(address, bytes, data.lds_src ? 1 : bytes));
  }
}

} // namespace

TracePlugin::TracePlugin() : ExecutionPlugin("trace") {}

util::Result TracePlugin::initialize(const char *config_json, util::DiagnosticEmitter diagnostic) {
  flexbuffers::Builder builder;
  flatbuffers::Parser parser;
  if (!config_json || !parser.ParseFlexBuffer(config_json, nullptr, &builder)) {
    return diagnostic.emit() << "Trace plugin configuration is not valid JSON";
  }
  const auto root = flexbuffers::GetRoot(builder.GetBuffer());
  const auto config = root.AsMap();
  const auto dispatch = config["dispatch"];
  const auto workgroup = config["workgroup"];
  if (!root.IsMap() || !trace_id(dispatch) || !trace_id(workgroup)) {
    return diagnostic.emit()
           << "Trace plugin requires unsigned 32-bit 'dispatch' and 'workgroup' IDs";
  }
  unsigned events = Lds | Wait | Barrier;
  const auto event_config = config["events"];
  if (!event_config.IsNull()) {
    if (!event_config.IsUntypedVector() || event_config.AsVector().size() == 0) {
      return diagnostic.emit() << "Trace plugin 'events' must be a nonempty array of event names";
    }
    constexpr std::pair<std::string_view, Event> options[] = {{"instruction", InstructionEvent},
                                                              {"memory", Memory},
                                                              {"lds", Lds},
                                                              {"wait", Wait},
                                                              {"barrier", Barrier}};
    const auto names = event_config.AsVector();
    events = 0;
    for (size_t i = 0; i < names.size(); ++i) {
      const auto name = names[i];
      const auto entry = std::ranges::find(options, name.AsString().str(),
                                           &std::pair<std::string_view, Event>::first);
      if (!name.IsString() || entry == std::end(options)) {
        return diagnostic.emit()
               << "Trace plugin event must be instruction, memory, lds, wait, or barrier";
      }
      events |= entry->second;
    }
  }
  selection_ = {dispatch.AsUInt32(), workgroup.AsUInt32()};
  events_ = events;
  return util::Result::success();
}

const TracePlugin::TraceWave *TracePlugin::state(const amdgpu::Wavefront &wave) const {
  return static_cast<const TraceWave *>(wave.plugin_state(slot_index()));
}

bool TracePlugin::observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *wave) const {
  return wave && wave->has_plugin_state(slot_index());
}

void TracePlugin::onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) {
  if (info.dispatch_id == selection_.dispatch) {
    sink().write(std::format("TRACE dispatch={} wg={} event=dispatch kernel={} symbol={}\n",
                             info.dispatch_id, selection_.workgroup, info.kernelNameOrUnknown(),
                             info.kernelSymbolOrUnknown()));
  }
}

void TracePlugin::onAmdgpuWorkgroupDispatched(uint32_t dispatch, uint32_t workgroup, uint32_t,
                                              uint32_t, std::span<amdgpu::Wavefront *> waves) {
  if (selection_.matches(dispatch, workgroup)) {
    for (uint32_t index = 0; index < waves.size(); ++index) {
      waves[index]->set_plugin_state(slot_index(), std::make_unique<TraceWave>(index));
    }
  }
}

void TracePlugin::onAmdgpuWavefrontHalted(amdgpu::Wavefront &wave) {
  if (wave.has_plugin_state(slot_index())) {
    wave.set_plugin_state(slot_index(), nullptr);
  }
}

void TracePlugin::onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wave) {
  onAmdgpuWavefrontHalted(wave);
}

void TracePlugin::onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                                   amdgpu::Wavefront &wave) {
  const auto op = inst.amdgpu_operation();
  const char *event = nullptr;
  if (enabled(Wait) && (inst.is_waitcnt() || inst.has_embedded_memory_wait())) {
    event = "wait";
  } else if (enabled(Barrier) && (inst.is_barrier() || inst.mnemonic().starts_with("s_barrier"))) {
    event = "barrier";
  } else if (enabled(Lds) && (op == amdgpu::Operation::TENSOR_LOAD_TO_LDS ||
                              op == amdgpu::Operation::TENSOR_STORE_FROM_LDS)) {
    event = "tensor";
  } else if (enabled(InstructionEvent)) {
    event = "instruction";
  }
  if (event) {
    sink().write(std::format("{} event={} inst={}\n",
                             trace_instruction(wave, state(wave)->index, pc), event,
                             inst.disassemble()));
  }
}

void TracePlugin::onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                             const Instruction &inst, amdgpu::Wavefront &wave) {
  const auto prefix = trace_instruction(wave, state(wave)->index, access.pc);
  if (enabled(Memory)) {
    std::string addresses = format_lane_addresses(access.addresses, access.request_lane_mask);
    if (!access.secondary_addresses.empty()) {
      addresses += " secondary=" +
                   format_lane_addresses(access.secondary_addresses, access.request_lane_mask);
    }
    for (const auto &tap : access.image_sample_footprints) {
      addresses += " tap=" + format_lane_addresses(tap.addresses, tap.lane_mask);
    }
    sink().write(std::format(
        "{} event=memory route={} space={} access={} request_lanes={:#018x} addr={} inst={}\n",
        prefix, amdgpu::memory_route_name(access.route),
        amdgpu::decoded_memory_space_name(access.decoded_space), direction(access),
        access.request_lane_mask, addresses, inst.disassemble()));
  }
  if (!enabled(Lds) || access.route == amdgpu::MemoryRoute::UNKNOWN || access.flat_dds_lane_mask ||
      access.decoded_space == amdgpu::DecodedMemorySpace::GDS) {
    return;
  }
  IntervalSet ranges;
  IntervalSet src2;
  const char *kind = direction(access);
  if (access.route == amdgpu::MemoryRoute::LOCAL || access.flat_local_lane_mask) {
    collect_ds_ranges(access, *inst.data_as<amdgpu::VectorMemState>(), wave, ranges, src2);
  } else if (access.lds_destination || !access.lds_source_addresses.empty()) {
    const auto &data = *inst.data_as<amdgpu::VectorMemState>();
    if (data.rejects_routed_access()) {
      return;
    }
    collect_copy_ranges(access, data, wave, ranges);
    kind = access.lds_destination ? "write" : "read";
  }
  const auto write_ranges = [&](IntervalSet &bytes, std::string_view access_kind) {
    if (bytes.empty()) {
      return;
    }
    bytes.finalize();
    std::string output;
    for (const auto &range : bytes) {
      append_trace_range(output, range.start, range.end);
    }
    sink().write(std::format("{} event=lds access={} ranges={} inst={}\n", prefix, access_kind,
                             output, inst.disassemble()));
  };
  write_ranges(ranges, kind);
  write_ranges(src2, "read");
}

void TracePlugin::onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                                          const amdgpu::Wavefront &wave) {
  if (issue.lds_ranges.empty()) {
    return;
  }
  std::string ranges;
  for (const auto &range : issue.lds_ranges) {
    append_trace_range(ranges, range.address, uint64_t{range.address} + range.bytes);
  }
  sink().write(std::format("{} event=lds access={} ranges={}\n",
                           trace_instruction(wave, state(wave)->index, wave.pc),
                           issue.is_load ? "write" : "read", ranges));
}

void TracePlugin::onAmdgpuLdsDirectRead(const amdgpu::Wavefront &wave, uint32_t address,
                                        uint32_t bytes, uint32_t lane) {
  sink().write(std::format("{} event=lds access=read ranges=[{},{}) lane={}\n",
                           trace_instruction(wave, state(wave)->index, wave.pc), address,
                           uint64_t{address} + bytes, lane));
}

void TracePlugin::writeBarrier(const amdgpu::Wavefront &wave, const BarrierRound &round,
                               std::string_view event) {
  if (enabled(Barrier)) {
    if (const auto *current = state(wave)) {
      sink().write(std::format("{} event={} bit={} id={} generation={}\n",
                               trace_wave(wave, current->index), event, round.completion_bit,
                               round.named_id, round.generation));
    }
  }
}

void TracePlugin::onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wave,
                                          const BarrierRound &round) {
  writeBarrier(wave, round, "barrier_signal");
}

void TracePlugin::onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wave,
                                            const BarrierRound &round) {
  writeBarrier(wave, round, "barrier_pass");
}

} // namespace rocjitsu::plugins
