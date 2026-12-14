// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/lds_banks/plugin.h"

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"

#include <algorithm>
#include <format>
#include <memory>
#include <optional>
#include <vector>

namespace rocjitsu::plugins::lds_banks {
namespace {

std::string json_escape(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  for (const unsigned char character : value) {
    if (character == '"' || character == '\\') {
      out += '\\';
      out += static_cast<char>(character);
    } else if (character < 0x20) {
      out += std::format("\\u{:04x}", character);
    } else {
      out += static_cast<char>(character);
    }
  }
  return out;
}

std::optional<Target> target_of(const amdgpu::Wavefront &wf) {
  switch (wf.cu().arch()) {
  case rocjitsu::IsaFamily::Cdna4:
    return Target::Gfx950;
  case rocjitsu::IsaFamily::Cdna5:
    return Target::Gfx1250;
  default:
    return std::nullopt;
  }
}

// DS opcodes that move data through the LDS crossbar without addressing LDS memory.
bool addresses_no_lds(std::string_view mnemonic) {
  return mnemonic.find("permute") != std::string_view::npos ||
         mnemonic.find("swizzle") != std::string_view::npos ||
         mnemonic.find("gws") != std::string_view::npos || mnemonic.starts_with("ds_append") ||
         mnemonic.starts_with("ds_consume");
}

} // namespace

void PcStats::merge(const PcStats &other) {
  if (mnemonic.empty())
    mnemonic = other.mnemonic;
  issues += other.issues;
  cycles += other.cycles;
  ideal_cycles += other.ideal_cycles;
  conflicted_issues += other.conflicted_issues;
  inferred |= other.inferred;
  misaligned |= other.misaligned;
  unmodelled |= other.unmodelled;
  if (other.worst.extra_cycles > worst.extra_cycles) {
    worst = other.worst;
    worst_lds_base = other.worst_lds_base;
  }
}

LdsBanksPlugin::LdsBanksPlugin(const char * /*config_json*/) : ExecutionPlugin("lds-banks") {}

LdsBanksPlugin::~LdsBanksPlugin() { onShutdown(); }

void LdsBanksPlugin::onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) {
  std::lock_guard lock(mutex_);
  dispatches_[info.dispatch_id].info = info;
}

void LdsBanksPlugin::onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) {
  wf.set_plugin_state(slot_index(), std::make_unique<LdsBanksWavefrontState>());
}

void LdsBanksPlugin::onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                                const Instruction & /*inst*/,
                                                amdgpu::Wavefront &wf) {
  auto *state = static_cast<LdsBanksWavefrontState *>(wf.plugin_state(slot_index()));
  if (!state)
    return;
  const auto target = target_of(wf);
  if (!target)
    return;
  if (access.route == amdgpu::MemoryRoute::GLOBAL && access.lds_destination) {
    PcStats &stats = state->pcs[access.pc];
    if (stats.mnemonic.empty())
      stats.mnemonic = access.mnemonic;
    stats.unmodelled = true;
    ++stats.issues;
    return;
  }
  if (access.route != amdgpu::MemoryRoute::LOCAL || addresses_no_lds(access.mnemonic))
    return;
  const uint64_t mask =
      access.request_lane_mask & ~(access.flat_dds_lane_mask | access.flat_local_oob_lane_mask);
  if (mask == 0 || access.addresses.size() < access.wavefront_size ||
      (!access.secondary_addresses.empty() &&
       access.secondary_addresses.size() < access.wavefront_size))
    return;

  DsIssue issue;
  issue.mnemonic = access.mnemonic;
  issue.is_load = access.is_load;
  issue.is_atomic = access.atomic_op != amdgpu::AtomicOp::NONE;
  issue.wave_size = access.wavefront_size;
  issue.lane_mask = mask;
  issue.bytes_per_lane = static_cast<uint32_t>(access.bytes_per_lane());
  issue.addresses = access.addresses;
  issue.secondary_addresses = access.secondary_addresses;
  const IssueCost cost = issue_cost(*target, issue);

  PcStats &stats = state->pcs[access.pc];
  if (stats.mnemonic.empty())
    stats.mnemonic = access.mnemonic;
  ++stats.issues;
  stats.cycles += cost.cycles;
  stats.ideal_cycles += cost.ideal_cycles;
  stats.conflicted_issues += cost.extra_cycles() > 0;
  stats.inferred |= cost.inferred;
  stats.misaligned |= cost.misaligned;
  if (cost.example.extra_cycles > stats.worst.extra_cycles) {
    stats.worst = cost.example;
    stats.worst_lds_base = wf.lds_base();
  }
}

void LdsBanksPlugin::onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) {
  auto *state = static_cast<LdsBanksWavefrontState *>(wf.plugin_state(slot_index()));
  if (!state)
    return;
  {
    std::lock_guard lock(mutex_);
    // A wave that ends after its dispatch was emitted has no entry to merge into.
    auto dispatch = dispatches_.find(wf.dispatch_id());
    if (dispatch != dispatches_.end())
      for (const auto &[pc, stats] : state->pcs)
        dispatch->second.pcs[pc].merge(stats);
  }
  state->pcs.clear();
}

void LdsBanksPlugin::onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) {
  if (wf.has_plugin_state(slot_index()))
    onAmdgpuWavefrontHalted(wf);
}

void LdsBanksPlugin::onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) {
  std::lock_guard lock(mutex_);
  auto dispatch = dispatches_.find(dispatch_id);
  if (dispatch == dispatches_.end())
    return;
  dispatch->second.info.dispatch_id = dispatch_id;
  emit(dispatch->second);
  dispatches_.erase(dispatch);
}

void LdsBanksPlugin::onShutdown() {
  std::lock_guard lock(mutex_);
  for (const auto &[id, state] : dispatches_)
    emit(state);
  dispatches_.clear();
}

void LdsBanksPlugin::emit(const DispatchState &state) {
  const KernelDispatchInfo &info = state.info;
  std::vector<const PcMap::value_type *> sorted;
  uint64_t issues = 0, cycles = 0, ideal = 0, conflicted = 0;
  for (const auto &item : state.pcs) {
    sorted.push_back(&item);
    if (!item.second.unmodelled)
      issues += item.second.issues;
    cycles += item.second.cycles;
    ideal += item.second.ideal_cycles;
    conflicted += item.second.conflicted_issues;
  }
  std::sort(sorted.begin(), sorted.end(), [](const auto *lhs, const auto *rhs) {
    const uint64_t lhs_extra = lhs->second.cycles - lhs->second.ideal_cycles;
    const uint64_t rhs_extra = rhs->second.cycles - rhs->second.ideal_cycles;
    return lhs_extra != rhs_extra ? lhs_extra > rhs_extra : lhs->first < rhs->first;
  });
  const std::string head = std::format(
      "{{\"schema\":\"rocjitsu.lds_banks.v1\",\"dispatch_id\":{},\"kernel_name\":\"{}\","
      "\"kernel_symbol\":\"{}\"",
      info.dispatch_id, json_escape(info.kernelNameOrUnknown()),
      json_escape(info.kernelSymbolOrUnknown()));
  sink().write(std::format("{},\"record\":\"dispatch\",\"workgroups\":{},\"issues\":{},"
                           "\"cycles\":{},\"ideal_cycles\":{},\"extra_cycles\":{},"
                           "\"conflicted_issues\":{}}}\n",
                           head, info.workgroup_count, issues, cycles, ideal, cycles - ideal,
                           conflicted));
  for (const auto *item : sorted) {
    const PcStats &stats = item->second;
    std::string lanes, offsets;
    for (uint32_t index = 0; index < stats.worst.lane_count; ++index) {
      const char *separator = index ? "," : "";
      lanes += std::format("{}{}", separator, stats.worst.lanes[index]);
      offsets +=
          std::format("{}{}", separator, stats.worst.addresses[index] - stats.worst_lds_base);
    }
    sink().write(std::format(
        "{},\"record\":\"pc\",\"pc\":\"0x{:x}\",\"offset\":\"0x{:x}\",\"mnemonic\":\"{}\","
        "\"issues\":{},\"cycles\":{},\"ideal_cycles\":{},\"extra_cycles\":{},"
        "\"conflicted_issues\":{},\"inferred\":{},\"misaligned\":{},\"unmodelled\":{},"
        "\"worst\":{{\"extra_cycles\":{},\"phase\":{},\"residue\":{},\"lanes\":[{}],"
        "\"lds_offsets\":[{}]}}}}\n",
        head, item->first, item->first - info.entry_pc, json_escape(stats.mnemonic), stats.issues,
        stats.cycles, stats.ideal_cycles, stats.cycles - stats.ideal_cycles,
        stats.conflicted_issues, stats.inferred, stats.misaligned, stats.unmodelled,
        stats.worst.extra_cycles, stats.worst.phase, stats.worst.residue, lanes, offsets));
  }
}

} // namespace rocjitsu::plugins::lds_banks
