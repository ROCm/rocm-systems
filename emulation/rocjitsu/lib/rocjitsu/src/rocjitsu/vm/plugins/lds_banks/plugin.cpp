// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/lds_banks/plugin.h"

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"

#include "util/log.h"

#include "flatbuffers/util.h"

#include <algorithm>
#include <array>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::plugins::lds_banks {
namespace {

/// @brief A JSON string literal of `value`, or of "?" when `value` is not valid UTF-8.
std::string json_string(const std::string &value) {
  std::string out;
  if (!flatbuffers::EscapeString(value.c_str(), value.size(), &out, /*allow_non_utf8=*/false,
                                 /*natural_utf8=*/false)) {
    out = "\"?\"";
  }
  return out;
}

std::optional<Target> target_of(const KernelDispatchInfo &info) {
  switch (info.code_target) {
  case ROCJITSU_CODE_TARGET_GFX950:
    return Target::Gfx950;
  case ROCJITSU_CODE_TARGET_GFX1250:
    return Target::Gfx1250;
  case ROCJITSU_CODE_TARGET_INVALID:
    // code_target is invalid when the configuration's vm section has no target.
    // gfx950 is the only CDNA 4 target; CDNA 5 may be gfx1250 or gfx1251.
    if (info.isa_family == IsaFamily::Cdna4) {
      return Target::Gfx950;
    }
    [[fallthrough]];
  default:
    return std::nullopt;
  }
}

AtomicKind atomic_kind(amdgpu::AtomicOp op) {
  switch (op) {
  case amdgpu::AtomicOp::NONE:
    return AtomicKind::None;
  case amdgpu::AtomicOp::PK_ADD_F16:
  case amdgpu::AtomicOp::PK_ADD_BF16:
    return AtomicKind::PackedHalf;
  case amdgpu::AtomicOp::CMPSWAP:
    return AtomicKind::CompareSwap;
  default:
    return amdgpu::atomic_is_floating_point(op) ? AtomicKind::Float : AtomicKind::Integer;
  }
}

// DS opcodes that move data through the LDS crossbar without addressing LDS memory.
bool addresses_no_lds(std::string_view mnemonic) {
  return mnemonic.find("permute") != std::string_view::npos ||
         mnemonic.find("swizzle") != std::string_view::npos ||
         mnemonic.find("gws") != std::string_view::npos;
}

/// @brief Bounds one address set by the workgroup's LDS allocation as the LDS
///        pipeline does: clears from `mask` each lane that transfers no bytes,
///        and returns the bytes each lane transfers, or an empty span when every
///        lane left in `mask` transfers its whole request.
///
/// @details On gfx950, and for atomics on gfx1250, a lane transfers its whole
/// request or nothing. A gfx1250 load transfers whole elements of up to 4
/// bytes, a store whole bytes.
std::span<const uint32_t> bound_to_allocation(Target target,
                                              const amdgpu::MemoryAccessObservation &access,
                                              std::span<const uint64_t> addresses, uint64_t &mask,
                                              std::array<uint32_t, 64> &storage) {
  if (!access.lds_allocation) {
    return {};
  }
  const auto bytes = static_cast<uint32_t>(access.bytes_per_lane());
  uint32_t granule = bytes;
  if (target == Target::Gfx1250 && access.atomic_op == amdgpu::AtomicOp::NONE) {
    granule = access.is_load ? std::min(access.element_size_bytes, 4u) : 1u;
  }
  bool clipped = false;
  for (uint32_t lane = 0; lane < access.wavefront_size; ++lane) {
    storage[lane] = bytes;
    if (!((mask >> lane) & 1)) {
      continue;
    }
    storage[lane] = static_cast<uint32_t>(
        access.lds_allocation->retained_bytes(addresses[lane], bytes, granule));
    if (storage[lane] == 0) {
      mask &= ~(uint64_t{1} << lane);
    }
    clipped |= storage[lane] != 0 && storage[lane] < bytes;
  }
  if (!clipped) {
    return {};
  }
  return std::span<const uint32_t>(storage.data(), access.wavefront_size);
}

} // namespace

void PcStats::merge(const PcStats &other) {
  if (mnemonic.empty()) {
    mnemonic = other.mnemonic;
  }
  ds |= other.ds;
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
  const auto target = target_of(info);
  if (!target) {
    if (!unsupported_warned_.exchange(true)) {
      util::Logger::warn("plugin 'lds-banks': dispatch ", info.dispatch_id, " (",
                         info.kernelNameOrUnknown(),
                         ") is for neither gfx950 nor gfx1250; the plugin reports no dispatch "
                         "of another target");
    }
    return;
  }
  std::lock_guard lock(mutex_);
  DispatchState &state = dispatches_[info.dispatch_id];
  state.info = info;
  state.target = *target;
}

void LdsBanksPlugin::onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) {
  // A wave slot retains plugin state from its previous wave; clear it so that
  // a wave of an unobserved dispatch has none.
  wf.set_plugin_state(slot_index(), nullptr);
  std::lock_guard lock(mutex_);
  const auto dispatch = dispatches_.find(wf.dispatch_id());
  if (dispatch != dispatches_.end()) {
    wf.set_plugin_state(slot_index(),
                        std::make_unique<LdsBanksWavefrontState>(dispatch->second.target));
  }
}

bool LdsBanksPlugin::observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *wf) const {
  return wf != nullptr && wf->has_plugin_state(slot_index());
}

void LdsBanksPlugin::onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                                const Instruction & /*inst*/,
                                                amdgpu::Wavefront &wf) {
  if (!wf.has_plugin_state(slot_index())) {
    return;
  }
  auto *state = static_cast<LdsBanksWavefrontState *>(wf.plugin_state(slot_index()));
  const auto pc_stats = [&]() -> PcStats & {
    PcStats &stats = state->pcs[access.pc];
    if (stats.mnemonic.empty()) {
      stats.mnemonic = access.mnemonic;
    }
    return stats;
  };
  if (access.route == amdgpu::MemoryRoute::GLOBAL &&
      (access.lds_destination || !access.lds_source_addresses.empty())) {
    PcStats &stats = pc_stats();
    stats.unmodelled = true;
    ++stats.issues;
    return;
  }
  if (access.route != amdgpu::MemoryRoute::LOCAL ||
      access.decoded_space != amdgpu::DecodedMemorySpace::LOCAL ||
      addresses_no_lds(access.mnemonic)) {
    return;
  }
  // ds_append and ds_consume update one counter for the whole wave, so they
  // have no per-lane bank cost to model.
  if (access.atomic_op == amdgpu::AtomicOp::APPEND ||
      access.atomic_op == amdgpu::AtomicOp::CONSUME) {
    PcStats &stats = pc_stats();
    stats.ds = true;
    stats.unmodelled = true;
    ++stats.issues;
    return;
  }
  const bool dual = !access.secondary_addresses.empty();
  if (access.addresses.size() < access.wavefront_size ||
      (dual && access.secondary_addresses.size() < access.wavefront_size)) {
    PcStats &stats = pc_stats();
    stats.ds = true;
    stats.unmodelled = true;
    ++stats.issues;
    return;
  }

  DsIssue issue;
  issue.mnemonic = access.mnemonic;
  issue.is_load = access.is_load;
  issue.atomic = atomic_kind(access.atomic_op);
  issue.wave_size = access.wavefront_size;
  issue.lane_mask = access.request_lane_mask & ~access.ds_suppressed_lanes;
  issue.secondary_lane_mask = dual ? access.request_lane_mask & ~access.ds2_suppressed_lanes : 0;
  issue.bytes_per_lane = static_cast<uint32_t>(access.bytes_per_lane());
  issue.addresses = access.addresses;
  issue.secondary_addresses = access.secondary_addresses;
  std::array<uint32_t, 64> retained_storage, secondary_retained_storage;
  issue.retained_bytes = bound_to_allocation(state->target, access, access.addresses,
                                             issue.lane_mask, retained_storage);
  if (dual) {
    issue.secondary_retained_bytes =
        bound_to_allocation(state->target, access, access.secondary_addresses,
                            issue.secondary_lane_mask, secondary_retained_storage);
  }
  const IssueCost cost = issue_cost(state->target, issue);

  PcStats &stats = pc_stats();
  stats.ds = true;
  ++stats.issues;
  stats.cycles += cost.cycles;
  stats.ideal_cycles += cost.ideal_cycles;
  stats.conflicted_issues += cost.extra_cycles() > 0;
  stats.inferred |= cost.inferred;
  stats.misaligned |= cost.misaligned;
  stats.unmodelled |= cost.unmodelled;
  if (cost.example.extra_cycles > stats.worst.extra_cycles) {
    stats.worst = cost.example;
    stats.worst_lds_base = wf.lds_base();
  }
}

void LdsBanksPlugin::onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                                             const amdgpu::Wavefront &wf) {
  if (!wf.has_plugin_state(slot_index())) {
    return;
  }
  auto *state = static_cast<LdsBanksWavefrontState *>(wf.plugin_state(slot_index()));
  // The hook runs in the instruction's step, before the wave's PC advances.
  PcStats &stats = state->pcs[wf.pc];
  if (stats.mnemonic.empty()) {
    stats.mnemonic = issue.is_load ? "tensor_load_to_lds" : "tensor_store_from_lds";
  }
  stats.unmodelled = true;
  ++stats.issues;
}

void LdsBanksPlugin::onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) {
  if (!wf.has_plugin_state(slot_index())) {
    return;
  }
  auto *state = static_cast<LdsBanksWavefrontState *>(wf.plugin_state(slot_index()));
  {
    std::lock_guard lock(mutex_);
    // A wave that ends after its dispatch was emitted has no entry to merge into.
    auto dispatch = dispatches_.find(wf.dispatch_id());
    if (dispatch != dispatches_.end()) {
      for (const auto &[pc, stats] : state->pcs) {
        dispatch->second.pcs[pc].merge(stats);
      }
    }
  }
  wf.clear_plugin_state(slot_index());
}

void LdsBanksPlugin::onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) {
  onAmdgpuWavefrontHalted(wf);
}

void LdsBanksPlugin::onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) {
  std::lock_guard lock(mutex_);
  auto dispatch = dispatches_.find(dispatch_id);
  if (dispatch == dispatches_.end()) {
    return;
  }
  dispatch->second.info.dispatch_id = dispatch_id;
  emit(dispatch->second, true);
  dispatches_.erase(dispatch);
}

void LdsBanksPlugin::onShutdown() {
  std::lock_guard lock(mutex_);
  for (const auto &[id, state] : dispatches_) {
    emit(state, false);
  }
  dispatches_.clear();
}

void LdsBanksPlugin::emit(const DispatchState &state, bool complete) {
  const KernelDispatchInfo &info = state.info;
  std::vector<const PcMap::value_type *> sorted;
  uint64_t issues = 0, cycles = 0, ideal = 0, conflicted = 0;
  for (const auto &item : state.pcs) {
    sorted.push_back(&item);
    if (item.second.ds) {
      issues += item.second.issues;
    }
    cycles += item.second.cycles;
    ideal += item.second.ideal_cycles;
    conflicted += item.second.conflicted_issues;
  }
  std::sort(sorted.begin(), sorted.end(), [](const auto *lhs, const auto *rhs) {
    const uint64_t lhs_extra = lhs->second.cycles - lhs->second.ideal_cycles;
    const uint64_t rhs_extra = rhs->second.cycles - rhs->second.ideal_cycles;
    return lhs_extra != rhs_extra ? lhs_extra > rhs_extra : lhs->first < rhs->first;
  });
  const std::string head =
      std::format("{{\"schema\":\"rocjitsu.lds_banks.v1\",\"dispatch_id\":{}", info.dispatch_id);
  sink().write(std::format("{},\"record\":\"dispatch\",\"complete\":{},\"workgroups\":{},"
                           "\"issues\":{},\"cycles\":{},\"ideal_cycles\":{},"
                           "\"extra_cycles\":{},\"conflicted_issues\":{},\"kernel_name\":{},"
                           "\"kernel_symbol\":{}}}\n",
                           head, complete, info.workgroup_count, issues, cycles, ideal,
                           cycles - ideal, conflicted, json_string(info.kernelNameOrUnknown()),
                           json_string(info.kernelSymbolOrUnknown())));
  // Offsets are from the kernel symbol, as a disassembler shows it, rather than
  // from the first executed instruction, which can skip a preload prologue.
  const uint64_t code_entry = info.code_entry_pc != 0 ? info.code_entry_pc : info.entry_pc;
  for (const auto *item : sorted) {
    const PcStats &stats = item->second;
    // A device function placed before the kernel entry has a negative offset.
    const bool before_entry = item->first < code_entry;
    std::string lanes, offsets;
    for (uint32_t index = 0; index < stats.worst.lane_count; ++index) {
      const char *separator = index ? "," : "";
      lanes += std::format("{}{}", separator, stats.worst.lanes[index]);
      offsets +=
          std::format("{}{}", separator, stats.worst.addresses[index] - stats.worst_lds_base);
    }
    sink().write(std::format(
        "{},\"record\":\"pc\",\"pc\":\"0x{:x}\",\"offset\":\"{}0x{:x}\",\"mnemonic\":{},"
        "\"issues\":{},\"cycles\":{},\"ideal_cycles\":{},\"extra_cycles\":{},"
        "\"conflicted_issues\":{},\"inferred\":{},\"misaligned\":{},\"unmodelled\":{},\"ds\":{},"
        "\"worst\":{{\"extra_cycles\":{},\"phase\":{},\"residue\":{},\"lanes\":[{}],"
        "\"lds_offsets\":[{}]}}}}\n",
        head, item->first, before_entry ? "-" : "",
        before_entry ? code_entry - item->first : item->first - code_entry,
        json_string(stats.mnemonic), stats.issues, stats.cycles, stats.ideal_cycles,
        stats.cycles - stats.ideal_cycles, stats.conflicted_issues, stats.inferred,
        stats.misaligned, stats.unmodelled, stats.ds, stats.worst.extra_cycles, stats.worst.phase,
        stats.worst.residue, lanes, offsets));
  }
}

} // namespace rocjitsu::plugins::lds_banks
