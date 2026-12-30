// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/isa_family.h"

#include "rj_array/rj_array.h"
#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/fp_mode.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/tensor_dma.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/vm/amdgpu/coalesced_lane_runs.h"
#include "rocjitsu/vm/amdgpu/cu/buffer_format.h"
#include "rocjitsu/vm/amdgpu/cu/cluster_lds_multicast.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/graphics/bvh_intersection.h"
#include "rocjitsu/vm/amdgpu/cu/indexed_ds_bounds.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/lds_barrier_cell.h"
#include "rocjitsu/vm/amdgpu/cu/lds_stack.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/ordered_count.h"
#include "rocjitsu/vm/amdgpu/cu/texel_byte_range.h"
#include "rocjitsu/vm/amdgpu/cu/vgpr_writeback.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/translated_local_cache_policy.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

void MemoryPipeline::set_statistics(const stats::ScopeHandle &scope, std::string_view pipeline) {
  assert(statistics_operations_.empty() && empty());
  statistics_.bind(scope, pipeline);
  if (statistics_.track_lifecycle()) {
    statistics_operations_.reserve(1);
  }
}

void MemoryPipeline::begin_statistics(Instruction *inst, const Wavefront &wf) {
  if (!statistics_.track_lifecycle()) {
    return;
  }
  statistics_operations_.push_back({inst, &wf, wf.dispatch_generation()});
  statistics_.accept();
}

void MemoryPipeline::finish_statistics(Instruction *inst,
                                       MemoryPipelineStatistics::Terminal terminal) {
  if (!statistics_.track_lifecycle()) {
    return;
  }
  const auto operation =
      std::ranges::find(statistics_operations_, inst, &StatisticsOperation::inst);
  // Cancellation can settle deferred writeback before its callback arrives.
  if (operation == statistics_operations_.end()) {
    return;
  }
  *operation = statistics_operations_.back();
  statistics_operations_.pop_back();
  statistics_.finish(terminal);
}

void MemoryPipeline::finish_statistics() {
  for ([[maybe_unused]] const auto &operation : statistics_operations_) {
    statistics_.finish(MemoryPipelineStatistics::Terminal::Cancelled);
  }
  statistics_operations_.clear();
  statistics_.retry_depth(0);
}

MemoryPipeline::~MemoryPipeline() {
  finish_statistics();
  while (!issued_.empty()) {
    delete issued_.front().inst;
    issued_.pop();
  }
  while (!returned_.empty()) {
    delete returned_.front().inst;
    returned_.pop();
  }
}

MemoryPipeline::WaitCounterTokens
MemoryPipeline::WaitCounterTokens::from_issue(const MemoryIssueInfo &issue) {
  WaitCounterTokens counters;
  for (const auto obligation : issue.counter_obligations()) {
    for (uint8_t token = 0; token < obligation.counter_increment(); ++token) {
      assert(counters.size < counters.types.size());
      counters.types[counters.size++] = obligation.wait_counter_type();
    }
  }
  return counters;
}

MemoryPipeline::WaitCounterTokens MemoryPipeline::issue_counters(const Instruction &inst) const {
  WaitCounterTokens counters;
  const DynamicInstState *state = inst.data();
  const auto *issue = inst.amdgpu_memory_issue_info();
  if (state && (state->tag() == GLOBAL_MEM || state->tag() == LOCAL_MEM)) {
    const auto &routed = inst.data_as<VectorMemState>()->routed_issue_info;
    if (routed) {
      issue = &*routed;
    }
  }
  if (issue) {
    return WaitCounterTokens::from_issue(*issue);
  }

  WaitCounterType counter = counter_type_;
  if (state != nullptr) {
    switch (state->tag()) {
    case SCALAR_MEM:
      counter = inst.data_as<ScalarMemState>()->wait_counter_type;
      break;
    case GLOBAL_MEM:
    case LOCAL_MEM:
      counter = inst.data_as<VectorMemState>()->wait_counter_type;
      break;
    default:
      break;
    }
  }
  counters.types[counters.size++] = counter;
  return counters;
}

void MemoryPipeline::acquire_wait_counters(Wavefront &wf, const WaitCounterTokens &counters) {
  for (uint8_t i = 0; i < counters.size; ++i) {
    wf.wait_counters().increment(counters.types[i]);
  }
}

void MemoryPipeline::release_wait_counters(Wavefront &wf, const WaitCounterTokens &counters) {
  for (uint8_t i = 0; i < counters.size; ++i) {
    wf.release_wait_counter(counters.types[i]);
  }
}

void MemoryPipeline::record_issue_charges(Wavefront &wf, const WaitCounterTokens &counters) {
  if (!wf.recording_issue()) {
    return;
  }
  for (uint8_t i = 0; i < counters.size; ++i) {
    wf.record_issue_charge(counters.types[i]);
  }
}

template <typename Backend>
VmAccessOutcome MemoryPipeline::complete_entry(const PipelineEntry &entry,
                                               std::unique_ptr<Instruction> &inst) {
  assert(inst.get() == entry.inst);
  // Keep the caller empty during writeback. Restore its ownership on scope exit
  // unless the backend has taken the completion callback.
  const auto return_to_caller = [&inst](Instruction *pending) noexcept { inst.reset(pending); };
  std::unique_ptr<Instruction, decltype(return_to_caller)> writeback_owner(inst.release(),
                                                                           return_to_caller);
  const auto take_completion = [&]() -> MemoryAccessDeferredCompletion {
    assert(writeback_owner.get() == entry.inst);
    MemoryAccessDeferredCompletion callback = [this, inst = entry.inst, wf = entry.wf,
                                               counters = entry.counters,
                                               wave_generation = entry.wave_generation]() {
      std::unique_ptr<Instruction> completed(inst);
      // The backend can complete after step() returns. Releasing the last
      // counter can retire the wave, so flush at the outermost guard exit.
      wf->raw_cu().with_wave_state_locked(
          [&] { finish_completed_access(completed, *wf, counters, wave_generation); });
    };
    writeback_owner.release();
    return callback;
  };
  auto &backend = static_cast<Backend &>(*this);
  const auto completion = backend.complete_access(*entry.inst, *entry.wf,
                                                  MemoryAccessCompletionFactory{take_completion});
  if (completion == MemoryAccessCompletion::Deferred) {
    // The callback can run inline and destroy the instruction before return.
    assert(!writeback_owner);
    return VmAccessOutcome::Complete;
  }
  writeback_owner.release();
  inst.reset(entry.inst);
  if (completion == MemoryAccessCompletion::Failed) {
    finish_statistics(entry.inst, MemoryPipelineStatistics::Terminal::Failed);
    [[maybe_unused]] const bool cancelled = cancel_wait_check_issue(entry);
    assert(cancelled && "Rejected writeback has no matching wait-check producer");
    // Failure cleanup must not resume a waiter or retire an ENDING wave.
    for (uint8_t index = 0; index < entry.counters.size; ++index) {
      entry.wf->wait_counters().decrement(entry.counters.types[index]);
    }
    if (entry.wf->state() == WfState::VM_RETRY) {
      entry.wf->set_state(WfState::RUNNING);
    }
    if (entry.wf->instruction_execution_failed()) {
      entry.wf->preserve_instruction_execution_error_mnemonic(entry.inst->mnemonic());
    }
    inst.reset();
    return VmAccessOutcome::Malformed;
  }
  finish_completed_access(inst, *entry.wf, entry.counters, entry.wave_generation);
  return VmAccessOutcome::Complete;
}

namespace {
bool try_complete_dense_lds_load(Instruction &inst, Wavefront &wf, ComputeUnitCore &cu);
} // namespace

template <typename Backend, bool Record>
VmAccessOutcome MemoryPipeline::issue_impl(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                           bool retain_unavailable, bool routing_observed,
                                           WaitCounterTokens *charged) {
  begin_statistics(inst.get(), wf);
  const WaitCounterTokens counters = issue_counters(*inst);
  acquire_wait_counters(wf, counters);
  // On unobserved initial CU issue, the response is private and retired
  // immediately after completion. Fold its writeback into the LDS read.
  if constexpr (!Record && std::is_same_v<Backend, CuMemoryPipeline<LocalMemPipeline>> &&
                !util::Logger::group_enabled(util::Logger::GROUP_VM)) {
    if (!routing_observed && !statistics_.track_lifecycle() && wf.raw_cu().plugin_group().empty() &&
        try_complete_dense_lds_load(*inst, wf, wf.raw_cu())) {
      finish_completed_access(inst, wf, counters, wf.dispatch_generation());
      return VmAccessOutcome::Complete;
    }
  }
  const VmAccessOutcome access = static_cast<Backend &>(*this).initiate_access(*inst, wf);
  const PipelineEntry entry{.inst = inst.get(),
                            .wf = &wf,
                            .counters = counters,
                            .wave_generation = wf.dispatch_generation(),
                            .issue_pc = wf.pc,
                            .routing_observed = routing_observed};
  VmAccessOutcome outcome;
  if (access != VmAccessOutcome::Complete) [[unlikely]] {
    outcome = handle_incomplete_issue(entry, inst, access, retain_unavailable);
  } else {
    outcome = complete_entry<Backend>(entry, inst);
  }
  // Accepted accesses include queued retries. Faults and rejected writebacks
  // release their counters without charging the instruction.
  if constexpr (Record) {
    *charged = outcome == VmAccessOutcome::Complete ? counters : WaitCounterTokens{};
  } else if constexpr (std::is_same_v<Backend, MemoryPipeline>) {
    if (outcome == VmAccessOutcome::Complete) {
      record_issue_charges(wf, counters);
    }
  }
  return outcome;
}

// All backends use the same retry queue and terminal fault protocol.
VmAccessOutcome MemoryPipeline::handle_incomplete_issue(const PipelineEntry &entry,
                                                        std::unique_ptr<Instruction> &inst,
                                                        VmAccessOutcome access,
                                                        bool retain_unavailable) {
  Wavefront &wf = *entry.wf;
  if (access == VmAccessOutcome::Unavailable) {
    statistics_.unavailable();
    if (retain_unavailable) {
      issued_.push(entry);
      inst.release();
      statistics_.retry_depth(issued_.size());
      wf.set_state(WfState::VM_RETRY);
      wf.cu().request_functional_yield();
      return VmAccessOutcome::Complete;
    }
  }
  const bool faulted = access != VmAccessOutcome::Unavailable || wf.instruction_execution_failed();
  finish_statistics(inst.get(), faulted ? MemoryPipelineStatistics::Terminal::Failed
                                        : MemoryPipelineStatistics::Terminal::Cancelled);
  if (faulted) {
    // Discard the diagnostic producer before losing the instruction.
    [[maybe_unused]] const bool cancelled = cancel_wait_check_issue(entry);
    assert(cancelled && "Faulted memory issue has no matching wait-check producer");
  }
  release_wait_counters(wf, entry.counters);
  if (wf.instruction_execution_failed()) {
    wf.preserve_instruction_execution_error_mnemonic(inst->mnemonic());
  }
  inst.reset();
  return access;
}

VmAccessOutcome MemoryPipeline::issue(Instruction *inst, Wavefront &wf) {
  std::unique_ptr<Instruction> owner(inst);
  return issue_impl(owner, wf, false, false);
}

VmAccessOutcome MemoryPipeline::issue_deferred(Instruction *inst, Wavefront &wf,
                                               bool routing_observed) {
  std::unique_ptr<Instruction> owner(inst);
  return issue_impl(owner, wf, true, routing_observed);
}

VmAccessOutcome MemoryPipeline::issue_deferred(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                               bool routing_observed) {
  return issue_impl(inst, wf, true, routing_observed);
}

template <typename Backend>
VmAccessOutcome CuMemoryPipeline<Backend>::issue_routed(std::unique_ptr<Instruction> &inst,
                                                        Wavefront &wf, bool observed) {
  return this->template issue_impl<CuMemoryPipeline>(inst, wf, true, observed);
}

template <typename Backend>
VmAccessOutcome
CuMemoryPipeline<Backend>::issue_routed(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                        bool observed, MemoryPipeline::WaitCounterTokens &charged) {
  return this->template issue_impl<CuMemoryPipeline, true>(inst, wf, true, observed, &charged);
}

template class CuMemoryPipeline<GlobalMemPipeline>;
template class CuMemoryPipeline<ScalarMemPipeline>;
template class CuMemoryPipeline<LocalMemPipeline>;

void MemoryPipeline::defer_unavailable(Instruction *inst, Wavefront &wf) {
  begin_statistics(inst, wf);
  statistics_.unavailable();
  const WaitCounterTokens counters = issue_counters(*inst);
  acquire_wait_counters(wf, counters);
  record_issue_charges(wf, counters);
  issued_.push({.inst = inst,
                .wf = &wf,
                .counters = counters,
                .wave_generation = wf.dispatch_generation(),
                .issue_pc = wf.pc});
  statistics_.retry_depth(issued_.size());
  wf.set_state(WfState::VM_RETRY);
  wf.cu().request_functional_yield();
}

bool MemoryPipeline::rewind_unavailable_load(Wavefront &wf) {
  // VM_RETRY prevents further instruction issue, so the one retained load is
  // the next architectural instruction. Never replay multiple operations whose
  // ordering or side effects cannot be recovered from this queue alone.
  if (wf.state() != WfState::VM_RETRY) {
    return false;
  }
  Instruction *load = nullptr;
  PipelineEntry replay{};
  for (auto entries = issued_; !entries.empty(); entries.pop()) {
    const auto &entry = entries.front();
    if (entry.wf != &wf || entry.wave_generation != wf.dispatch_generation()) {
      continue;
    }
    if (load) {
      return false;
    }
    const auto *state = entry.inst->data();
    if (state->tag() == SCALAR_MEM) {
      const auto &scalar = *entry.inst->data_as<ScalarMemState>();
      if (!scalar.is_load || scalar.atomic_op != AtomicOp::NONE) {
        return false;
      }
    } else if (state->tag() == GLOBAL_MEM) {
      const auto &vector = *entry.inst->data_as<VectorMemState>();
      if (!vector.is_load || vector.atomic_op != AtomicOp::NONE || vector.lds_dst) {
        return false;
      }
    } else {
      return false;
    }
    load = entry.inst;
    replay = entry;
  }
  if (!load) {
    return false;
  }
  if (!cancel_wait_check_issue(replay)) {
    return false;
  }
  const size_t pending = issued_.size();
  for (size_t i = 0; i < pending; ++i) {
    auto entry = issued_.front();
    issued_.pop();
    if (entry.inst != load) {
      issued_.push(entry);
      continue;
    }
    finish_statistics(entry.inst, MemoryPipelineStatistics::Terminal::Cancelled);
    wf.pc = entry.issue_pc;
    release_wait_counters(wf, entry.counters);
    delete entry.inst;
    wf.set_state(WfState::RUNNING);
  }
  statistics_.retry_depth(issued_.size());
  return true;
}

bool MemoryPipeline::cancel_wait_check_issue(const PipelineEntry &entry) {
  auto &wf = *entry.wf;
  if (auto *scoreboard = wf.memory_wait_scoreboard();
      scoreboard && entry.inst->is_memory_wait_producer()) {
    bool xcnt = false;
    // An unavailable load with replay-source checking has an outstanding X
    // position. MODE gates VMEM groups; scalar loads always use their X group.
    if (scoreboard->outstanding(WaitCounterKind::X)) {
      const auto events =
          waitcheck_detail::WaitcheckTarget::classify_events(*entry.inst, wf.cu().arch());
      if (events.failed()) {
        return false;
      }
      const auto xevent = std::ranges::find(events.value(), WaitCounterKind::X,
                                            &waitcheck_detail::ClassifiedEvent::counter);
      xcnt =
          xevent != events.value().end() &&
          (xevent->kind == waitcheck_detail::WaitEventKind::Smem || (wf.mode_raw() & (1u << 25)));
    }
    WaitCounterTokens issued = entry.counters;
    const auto *state = entry.inst->data();
    if ((state->tag() == GLOBAL_MEM || state->tag() == LOCAL_MEM) &&
        !entry.inst->data_as<VectorMemState>()->exec_mask) {
      const util::FailureOr<WaitcntModel> model = waitcnt_model(wf.cu().arch());
      if (model.failed()) {
        return false;
      }
      issued.size = 0;
      for (const auto counter : std::span(entry.counters.types).first(entry.counters.size)) {
        // track_memory_wait omits empty-EXEC positions only when no older
        // request occupies this counter. Pipeline counters are still acquired.
        if (scoreboard->outstanding(canonical_wait_counter(counter, model.value()))) {
          issued.types[issued.size++] = counter;
        }
      }
    }
    if (!scoreboard->cancel_last_issue(entry.issue_pc, std::span(issued.types).first(issued.size),
                                       wf.cu().arch(), xcnt)) {
      return false;
    }
  }
  if (entry.routing_observed) {
    wf.raw_cu().plugin_group().onAmdgpuMemoryAccessCancelled(*entry.inst, wf);
  }
  return true;
}

void MemoryPipeline::cancel(Wavefront &wf) {
  std::erase_if(statistics_operations_, [&](const StatisticsOperation &operation) {
    if (operation.wf != &wf || operation.wave_generation != wf.dispatch_generation()) {
      return false;
    }
    statistics_.finish(MemoryPipelineStatistics::Terminal::Cancelled);
    return true;
  });
  if (issued_.empty()) {
    statistics_.retry_depth(0);
    return;
  }
  std::queue<PipelineEntry> retained;
  while (!issued_.empty()) {
    PipelineEntry entry = issued_.front();
    issued_.pop();
    if (entry.wf == &wf && entry.wave_generation == wf.dispatch_generation()) {
      delete entry.inst;
      continue;
    }
    retained.push(entry);
  }
  issued_.swap(retained);
  statistics_.retry_depth(issued_.size());
}

void MemoryPipeline::tick() { retry_entries(true, 0, 0); }

void MemoryPipeline::retry_for_queue(uint32_t process_id, uint32_t queue_id) {
  retry_entries(false, process_id, queue_id);
}

void MemoryPipeline::retry_entries(bool all_queues, uint32_t process_id, uint32_t queue_id) {
  const std::size_t pending = issued_.size();
  for (std::size_t index = 0; index < pending && !issued_.empty(); ++index) {
    PipelineEntry entry = issued_.front();
    issued_.pop();
    statistics_.retry_depth(issued_.size());
    if (!all_queues && (entry.wf->process_id() != process_id || entry.wf->queue_id() != queue_id)) {
      issued_.push(entry);
      statistics_.retry_depth(issued_.size());
      continue;
    }
    if (entry.wf->dispatch_generation() != entry.wave_generation) {
      finish_statistics(entry.inst, MemoryPipelineStatistics::Terminal::Cancelled);
      delete entry.inst;
      continue;
    }
    statistics_.retry();
    const VmAccessOutcome access = initiate_access(*entry.inst, *entry.wf);
    if (access == VmAccessOutcome::Unavailable) {
      statistics_.unavailable();
      issued_.push(entry);
      statistics_.retry_depth(issued_.size());
      if (all_queues) {
        entry.wf->cu().request_functional_yield();
      }
      continue;
    }
    if (access == VmAccessOutcome::Complete) {
      std::unique_ptr<Instruction> completed(entry.inst);
      const VmAccessOutcome completion = complete_entry(entry, completed);
      if (completion != VmAccessOutcome::Complete && fault_handler_) {
        fault_handler_(*entry.wf, completion, entry.issue_pc);
        if (all_queues) {
          return;
        }
      }
      continue;
    }

    finish_statistics(entry.inst, MemoryPipelineStatistics::Terminal::Failed);
    // The retained instruction no longer owns a retry or a diagnostic producer.
    // An exception owner may keep this wave for replay; settle both before the
    // callback can suspend it, enter a trap handler, or cancel its dispatch.
    [[maybe_unused]] const bool cancelled = cancel_wait_check_issue(entry);
    assert(cancelled && "Deferred memory fault has no matching wait-check producer");
    release_wait_counters(*entry.wf, entry.counters);
    if (entry.wf->state() == WfState::VM_RETRY) {
      entry.wf->set_state(WfState::RUNNING);
    }
    delete entry.inst;
    if (fault_handler_) {
      fault_handler_(*entry.wf, access, entry.issue_pc);
    }
    if (all_queues) {
      return;
    }
    // Snapshot service must settle the other paused waves even when a retained
    // wave faults. The handler may cancel its dispatch and remove later entries;
    // the bounded pass rechecks the live queue before accessing the next one.
  }
}

namespace {

VmAccessOutcome
read_translated_with_peer_cache(TranslatedMemoryProgress &progress, uint32_t process_id,
                                uint64_t address, std::span<std::byte> bytes,
                                const MemoryPipeline::PeerCacheReadHandler &peer_cache_read);

uint32_t extend_scalar_load(const uint8_t *bytes, uint32_t elem_size, bool sign_extend) {
  uint32_t value = 0;
  std::memcpy(&value, bytes, elem_size);
  if (!sign_extend) {
    return value;
  }
  if (elem_size == 1) {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(value & 0xffu)));
  }
  if (elem_size == 2) {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(value & 0xffffu)));
  }
  return value;
}

VmDataRoute classify_scalar_data_route(const ScalarMemState &d, const GpuVmAccess &access) {
  const auto classify = [&](uint64_t address, std::size_t size) {
    return access.classify_data_route(address, size,
                                      d.atomic_op != AtomicOp::NONE ? VmAccessKind::Atomic
                                      : d.is_load                   ? VmAccessKind::Read
                                                                    : VmAccessKind::Write);
  };
  if (d.atomic_op != AtomicOp::NONE || d.elem_size < sizeof(uint32_t)) {
    return classify(d.addr,
                    d.elem_size < sizeof(uint32_t) ? d.elem_size : d.num_dwords * sizeof(uint32_t));
  }

  // A uniform local grant proves the route of every word. Without one,
  // classify individual words to preserve mixed peer routes and fault addresses.
  if (d.num_dwords > 1 && d.load_dword_mask == 0xffff &&
      access.local_grant_view(d.addr, d.num_dwords * sizeof(uint32_t))) {
    return VmDataRoute::Local;
  }
  VmDataRoute route = VmDataRoute::Local;
  for (uint32_t index = 0; index < d.num_dwords; ++index) {
    if ((d.load_dword_mask & (1u << index)) == 0) {
      continue;
    }
    const auto word = classify(d.addr + index * sizeof(uint32_t), sizeof(uint32_t));
    if (word == VmDataRoute::Faulted) {
      return word;
    }
    if (word == VmDataRoute::Deferred) {
      route = word;
    }
  }
  return route;
}

std::vector<ClusterLdsTarget> resolve_lds_write_targets(VectorMemState &d, Wavefront &wf,
                                                        ComputeUnitCore &cu) {
  std::vector<ClusterLdsTarget> targets;
  if (d.cluster_multicast && d.cluster_mcast_mask != 0) {
    if (auto *cluster = cu.cluster_operations()) {
      targets = cluster->lds_targets(wf.dispatch_id(), wf.wg_id(), d.cluster_mcast_mask);
    }
  }

  const bool writes_self =
      !d.cluster_multicast || d.cluster_mcast_mask == 0 ||
      (d.cluster_mcast_mask & cluster_multicast_rank_mask(wf.cluster_rank())) != 0;
  if (targets.empty() && writes_self) {
    targets.push_back({&cu, wf.wg_id(), d.lds_base, wf.cluster_rank()});
  }
  return targets;
}

util::Result write_lds_dst_load_direct(const VectorMemState &d, Lds &lds, uint32_t per_lane_bytes,
                                       uint64_t write_mask) {
  for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
    if ((write_mask & (1ULL << lane)) == 0) {
      continue;
    }
    uint32_t data_offset = lane * per_lane_bytes;
    if (data_offset + per_lane_bytes > d.response_data.size()) {
      return util::Result::failure();
    }
    const uint32_t output_bytes = d.lds_dword_extend ? d.num_elems * 4 : per_lane_bytes;
    uint32_t lds_addr =
        d.lds_per_lane_addr ? d.per_lane_lds_addr[lane] : d.lds_base + lane * output_bytes;
    if (lds_addr == kInvalidLdsAddress) {
      continue;
    }
    if (d.lds_dword_extend && d.elem_size < 4) {
      assert(d.num_elems == 1);
      uint32_t value = 0;
      std::memcpy(&value, &d.response_data[data_offset], d.elem_size);
      if (d.sign_extend) {
        value = d.elem_size == 1
                    ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(value)))
                    : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(value)));
      }
      lds.write32(lds_addr, value);
    } else {
      lds.write(lds_addr, &d.response_data[data_offset], per_lane_bytes);
    }
  }
  return util::Result::success();
}

MemoryAccessCompletion complete_lds_dst_load(const Instruction &inst, VectorMemState &d,
                                             Wavefront &wf, ComputeUnitCore &cu,
                                             const MemoryAccessCompletionFactory &take_completion) {
  uint32_t per_lane_bytes = d.num_elems * d.elem_size;
  std::vector<ClusterLdsTarget> targets;
  size_t target_count = 1;
  const bool cluster_downgrades_to_ordinary = d.cluster_multicast && wf.cluster_size() <= 1;
  if (d.cluster_multicast && !cluster_downgrades_to_ordinary) {
    targets = resolve_lds_write_targets(d, wf, cu);
    target_count = targets.size();
  }

  // Per-lane LDS-dst buffer load trace.
  util::Logger::vm([&](auto &os) {
    static thread_local uint64_t lds_dst_trace = 0;
    if (++lds_dst_trace > 80) {
      return;
    }
    os << std::format("{} wg[{}] wf[{}] BUF->LDS: lds_base={:#x} plb={} mcast={:#x} targets={}",
                      cu.full_path(), d.wg_id, d.wf_id, d.lds_base, per_lane_bytes,
                      d.cluster_mcast_mask, target_count);
    for (uint32_t ln = 0; ln < d.wf_size; ++ln) {
      if (!(d.lane_mask & (1ULL << ln))) {
        continue;
      }
      uint32_t v = 0;
      if (per_lane_bytes >= 4 &&
          static_cast<uint64_t>(ln) * per_lane_bytes + 4 <= d.response_data.size()) {
        std::memcpy(&v, &d.response_data[ln * per_lane_bytes], 4);
      }
      uint32_t lds_addr =
          d.lds_per_lane_addr ? d.per_lane_lds_addr[ln] : d.lds_base + ln * per_lane_bytes;
      if (lds_addr == kInvalidLdsAddress) {
        os << std::format(" L{}:@{:#x}->lds[dropped]", ln, d.per_lane_addr[ln]);
        continue;
      }
      os << std::format(" L{}:@{:#x}->lds[{:#x}]={:#x}", ln, d.per_lane_addr[ln], lds_addr, v);
    }
  });

  if (!d.cluster_multicast || cluster_downgrades_to_ordinary) {
    const uint64_t write_mask = lds_destination_write_mask(d, cu.arch());
    if (write_lds_dst_load_direct(d, wf.lds(), per_lane_bytes, write_mask).failed()) {
      wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                            "LDS-destination load payload too small");
      return MemoryAccessCompletion::Failed;
    }
    cu.plugin_group().onAmdgpuLdsDestinationWritten(inst, wf);
    return MemoryAccessCompletion::Complete;
  }

  auto txn = make_cluster_lds_multicast_transaction(d, wf, std::move(targets));
  auto result = cu.cluster_lds_multicast_engine().submit(std::move(txn), take_completion());

  if (result == ClusterLdsMulticastResult::InvalidPayload ||
      result == ClusterLdsMulticastResult::InvalidTarget) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                          result == ClusterLdsMulticastResult::InvalidPayload
                                              ? "cluster LDS multicast payload too small"
                                              : "cluster LDS multicast target out of range");
    return MemoryAccessCompletion::Failed;
  }
  return result == ClusterLdsMulticastResult::Deferred ? MemoryAccessCompletion::Deferred
                                                       : MemoryAccessCompletion::Complete;
}

/// @brief The shared writeback for one completion, or false when the per-lane
/// loop still has to take it.
/// @details Declines a missing format, a block transfer, a destination register
/// count mismatch (such as compact wave64 transpose), shared VGPRs, and a
/// response shorter than a whole wave: the writeback reads inactive lanes too.
/// The caller has checked ownership. Completion writes raw storage and sends no
/// register observation.
bool write_back_response(const VectorMemState &d, const Wavefront &wf, ComputeUnitCore &cu,
                         uint32_t dst_reg_base, uint32_t vgpr_count,
                         const std::vector<uint8_t> &response, uint64_t result_lanes) {
  // Dispatch admits only Wave32 and Wave64, no wider than Isa::WF_SIZE_MAX,
  // which is also the VGPR storage's lane count (ComputeUnitCore::dispatch_wf_at).
  assert((d.wf_size == 32 || d.wf_size == 64) && d.wf_size <= cu.vgpr_storage_lane_count());
  const uint32_t result_elems = d.atomic_op == AtomicOp::NONE ? d.num_elems : 1;
  const auto format =
      vgpr_writeback::format_of(d.elem_size, result_elems, d.sign_extend, d.d16_hi, d.d16_lo);
  if (!format || d.is_block_transfer) {
    return false;
  }
  const uint32_t reg_count = vgpr_writeback::regs(*format);
  if (reg_count != vgpr_count || wf.overlaps_shared_vgprs(dst_reg_base, reg_count)) {
    return false;
  }
  // Ensure the response buffer covers the wave footprint.
  if (response.size() < size_t{d.wf_size} * format->elem_size * format->num_elems) {
    return false;
  }
  // Mutable raw storage materializes a lazily backed register; with no lanes
  // to write, leave the destinations as the per-lane loop would.
  const uint64_t wave_mask = vgpr_writeback::prefix(d.wf_size);
  const uint64_t lanes = result_lanes & wave_mask;
  if (lanes == 0) {
    return true;
  }
  // Full-wave one-dword load: lane-major response data already matches VGPR
  // layout, so retain the direct bulk memcpy without dispatch or masked stores.
  if (lanes == wave_mask && format->elem_size == 4 && format->num_elems == 1) {
    std::memcpy(cu.raw_vgpr_data(dst_reg_base), response.data(),
                size_t{d.wf_size} * sizeof(uint32_t));
    return true;
  }
  uint32_t *dst[4];
  for (uint32_t r = 0; r < reg_count; ++r) {
    dst[r] = reinterpret_cast<uint32_t *>(cu.raw_vgpr_data(dst_reg_base + r));
  }
  // Each address of a dual B64 load has its own interleaved pair of dwords.
  // Split a full wave at a fixed stride without dispatching twice per instruction.
  if (d.ds2_active && d.elem_size == sizeof(uint64_t) && reg_count == 2 &&
      d.atomic_op == AtomicOp::NONE && lanes == wave_mask) {
    const uint32_t size = d.wf_size;
    const auto *src = response.data();
    for (uint32_t lane = 0; lane < size; ++lane) {
      std::memcpy(dst[0] + lane, src, sizeof(uint32_t));
      std::memcpy(dst[1] + lane, src + sizeof(uint32_t), sizeof(uint32_t));
      src += sizeof(uint64_t);
    }
    return true;
  }
  vgpr_writeback::write_back(cu.host_cpu_flags(), *format, dst, cu.sram_ecc(), d.wf_size, lanes,
                             response.data());
  return true;
}

MemoryAccessCompletion vector_complete(Instruction &inst, Wavefront &wf, ComputeUnitCore &cu,
                                       uint64_t result_lanes,
                                       const MemoryAccessCompletionFactory &take_completion) {
  auto &d = *inst.data_as<VectorMemState>();
  if (!d.is_load) {
    return MemoryAccessCompletion::Complete;
  }

  // Resident fetches preserve the shader-initialized status VGPR. A PRT NACK
  // writes a nonzero status only for the failing lanes. The RDNA3 and RDNA4
  // image TFE field (ISA section 10.1) places status after the returned texel.
  // For a returning compare-swap this overlaps the first comparison word.
  if (d.texel_status) {
    const auto &status = *d.texel_status;
    const uint64_t warnings = status.lod_warnings & ~status.failures;
    if (warnings) {
      wf.set_mode_raw(wf.mode_raw() | (1u << 10)); // MODE.LOD_CLAMPED is sticky.
    }
    uint64_t lanes = status.written_lanes();
    while (lanes) {
      const auto lane = std::countr_zero(lanes);
      lanes &= lanes - 1;
      const uint32_t flag = (status.failures & (uint64_t{1} << lane)) ? 1 : 2;
      cu.write_vgpr(d.dst_reg_base + d.destination_vgpr_count(), lane,
                    (uint32_t{status.lod[lane]} << 16) | flag);
    }
  }

  if (d.buffer_missing_lanes) {
    const uint32_t status = d.dst_reg_base + d.destination_vgpr_count();
    for (uint64_t lanes = d.buffer_missing_lanes; lanes; lanes &= lanes - 1) {
      cu.write_vgpr(status, std::countr_zero(lanes), 1);
    }
  }
  if (d.image_status) {
    const auto &status = *d.image_status;
    const uint64_t misses = status.written_misses();
    const uint64_t warnings = status.written_warnings();
    if (warnings && (wf.cu().arch() == rocjitsu::IsaFamily::Rdna3 ||
                     wf.cu().arch() == rocjitsu::IsaFamily::Rdna3_5)) {
      wf.set_mode_raw(wf.mode_raw() | (1u << 10)); // MODE.LOD_CLAMPED is sticky.
    }
    if (warnings && wf.cu().arch() == rocjitsu::IsaFamily::Rdna4) {
      wf.set_gfx12_excp_flag_user_extra_raw(wf.gfx12_excp_flag_user_extra_raw() | (1u << 31));
    }
    const uint32_t data_words = d.destination_vgpr_count();
    for (uint64_t lanes = misses | warnings; lanes; lanes &= lanes - 1) {
      const uint32_t lane = std::countr_zero(lanes);
      const uint32_t cause = (misses & (uint64_t{1} << lane)) ? 1u : 2u;
      cu.write_vgpr(d.dst_reg_base + data_words, lane,
                    (uint32_t{status.levels[lane]} << 16) | cause);
    }
  }
  if (d.bvh) {
    complete_bvh_intersection(wf, cu, d);
    return MemoryAccessCompletion::Complete;
  }

  if (d.buffer_components) {
    complete_buffer_format_load(wf, cu, d);
    if (d.lds_dst) {
      cu.plugin_group().onAmdgpuLdsDestinationWritten(inst, wf);
    }
    return MemoryAccessCompletion::Complete;
  }

  // Buffer load with LDS bit: scatter loaded data into LDS instead of VGPRs.
  // Each lane writes num_elems * elem_size bytes to LDS at lds_base + lane_offset.
  if (d.lds_dst) {
    return complete_lds_dst_load(inst, d, wf, cu, take_completion);
  }

  // Atomics: response layout is [lane * elem_size], regular loads are
  // [lane * (num_elems * elem_size) + elem * elem_size].
  bool is_atomic = (d.atomic_op != AtomicOp::NONE);
  uint32_t stride = is_atomic ? d.elem_size : d.num_elems * d.elem_size;
  uint32_t vgpr_count = d.destination_vgpr_count();
  if (!d.is_block_transfer && !cu.owns_vgpr_range(wf, d.dst_reg_base, vgpr_count)) {
    return MemoryAccessCompletion::Complete;
  }
  const auto writes_dword = [&](uint32_t word) {
    return d.block_dword_enabled(word) &&
           (!d.is_block_transfer || cu.owns_vgpr_range(wf, d.dst_reg_base + word, 1));
  };
  const uint32_t size = d.wf_size;
  const auto raw_storage = [&] {
    return size <= cu.vgpr_storage_lane_count() &&
           !wf.overlaps_shared_vgprs(d.dst_reg_base, vgpr_count);
  };

  // Zero destination VGPRs for OOB lanes. Per AMD ISA spec, out-of-bounds
  // buffer loads return 0. exec_mask is the effective issue mask; ordinary OOB
  // accesses retain it while architecturally ignored resource types clear it.
  // Lanes without a returned value receive zero if they were active at issue.
  const uint64_t oob_mask = d.exec_mask & ~result_lanes;
  if (oob_mask) {
    util::Logger::vm([&](auto &os) {
      static uint64_t oob_count = 0;
      if (++oob_count > 10) {
        return;
      }
      os << cu.full_path() << " wg[" << d.wg_id << "] wf[" << d.wf_id
         << "] OOB zeroing: exec=" << std::hex << d.exec_mask << " lane=" << d.lane_mask
         << " oob=" << oob_mask << std::dec << " dst=" << d.dst_reg_base << " vgprs=" << vgpr_count;
    });
    // Missing subword values also clear the entire destination dword, except
    // for D16 without ECC, which merges the zero with the untouched half.
    const bool preserve_half = !cu.sram_ecc() && d.elem_size <= 2 && (d.d16_hi || d.d16_lo);
    if (!preserve_half && raw_storage()) {
      const uint64_t wave_mask = size >= 64 ? UINT64_MAX : (uint64_t{1} << size) - 1;
      const uint64_t zero_lanes = oob_mask & wave_mask;
      if (zero_lanes) {
        for (uint32_t i = 0; i < vgpr_count; ++i) {
          if (!writes_dword(i)) {
            continue;
          }
          auto *destination = reinterpret_cast<uint32_t *>(cu.raw_vgpr_data(d.dst_reg_base + i));
          if (zero_lanes == wave_mask) {
            std::fill_n(destination, size, 0u);
          } else {
            for (uint64_t lanes = zero_lanes; lanes; lanes &= lanes - 1) {
              destination[std::countr_zero(lanes)] = 0;
            }
          }
        }
      }
    } else {
      for (uint32_t lane = 0; lane < size; ++lane) {
        if (!(oob_mask & (1ULL << lane))) {
          continue;
        }
        for (uint32_t i = 0; i < vgpr_count; ++i) {
          if (!writes_dword(i)) {
            continue;
          }
          uint32_t val = 0;
          if (preserve_half) {
            const uint32_t old = cu.read_vgpr_storage(d.dst_reg_base + i, lane);
            val = d.d16_hi ? (old & 0x0000FFFFu) : (old & 0xFFFF0000u);
          }
          cu.write_vgpr(d.dst_reg_base + i, lane, val);
        }
      }
    }
    if (!result_lanes) {
      return MemoryAccessCompletion::Complete;
    }
  }
  // Formats format_of() accepts. The loop below stays for what it declines.
  if (write_back_response(d, wf, cu, d.dst_reg_base, vgpr_count, d.response_data, result_lanes)) {
    return MemoryAccessCompletion::Complete;
  }
  // Whole dwords format_of() or write_back_response() declined, such as block
  // transfers, compact wave64 transposes, or >16-byte loads. Ownership is
  // already checked, and completion sends no register observation.
  if (!is_atomic && !d.sign_extend && d.elem_size == sizeof(uint32_t) && !d.d16_hi && !d.d16_lo &&
      raw_storage()) {
    const bool full_wave =
        (size == 32 && result_lanes == UINT32_MAX) || (size == 64 && result_lanes == UINT64_MAX);
    for (uint32_t i = 0; i < vgpr_count; ++i) {
      if (!writes_dword(i)) {
        continue;
      }
      auto *destination = reinterpret_cast<uint32_t *>(cu.raw_vgpr_data(d.dst_reg_base + i));
      if (full_wave) {
        const auto *source = d.response_data.data() + i * sizeof(uint32_t);
        if (vgpr_count == 1) {
          std::memcpy(destination, source, size * sizeof(uint32_t));
        } else if (stride == 16) {
          // Expose the fixed B128 stride for vectorization.
          for (uint32_t lane = 0; lane < size; ++lane) {
            std::memcpy(destination + lane, source + lane * 16, sizeof(uint32_t));
          }
        } else {
          for (uint32_t lane = 0; lane < size; ++lane) {
            std::memcpy(destination + lane, source + lane * stride, sizeof(uint32_t));
          }
        }
        continue;
      }
      uint64_t lanes = result_lanes;
      while (lanes) {
        const uint32_t lane = std::countr_zero(lanes);
        lanes &= lanes - 1;
        std::memcpy(&destination[lane], &d.response_data[lane * stride + i * sizeof(uint32_t)],
                    sizeof(uint32_t));
      }
    }
    return MemoryAccessCompletion::Complete;
  }
  for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
    if (!(result_lanes & (1ULL << lane))) {
      continue;
    }
    for (uint32_t i = 0; i < vgpr_count; ++i) {
      if (!writes_dword(i)) {
        continue;
      }
      uint32_t val = 0;
      uint32_t data_offset = lane * stride + i * 4;
      uint32_t copy_size =
          is_atomic ? std::min(d.elem_size - i * 4, 4u) : std::min(d.elem_size, 4u);
      // Constant sizes let the compiler inline common response-word copies.
      if (copy_size == 4) {
        std::memcpy(&val, &d.response_data[data_offset], 4);
      } else if (copy_size == 2) {
        std::memcpy(&val, &d.response_data[data_offset], 2);
      } else {
        std::memcpy(&val, &d.response_data[data_offset], copy_size);
      }
      if (d.sign_extend && i == 0 && d.elem_size < 4) {
        if (d.elem_size == 1) {
          val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(val)));
        } else if (d.elem_size == 2) {
          val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(val)));
        }
      }
      if (copy_size <= 2 && (d.d16_hi || d.d16_lo)) {
        if (cu.sram_ecc()) {
          if (d.d16_hi) {
            val = val << 16;
          } else {
            val = val & 0xFFFF;
          }
        } else {
          uint32_t old = cu.read_vgpr_storage(d.dst_reg_base + i, lane);
          if (d.d16_hi) {
            val = (old & 0xFFFF) | (val << 16);
          } else {
            val = (old & 0xFFFF0000) | (val & 0xFFFF);
          }
        }
      }
      cu.write_vgpr(d.dst_reg_base + i, lane, val);
    }
  }
  return MemoryAccessCompletion::Complete;
}

/// @brief Read data operand @p index of a scalar atomic as one T-wide value.
/// @details T is the atomic width. Operand 0 is the source; compare-swap's
/// compare value is operand 1.
template <typename T> T scalar_atomic_operand(const ScalarMemState &d, uint32_t index) {
  T value;
  std::memcpy(&value, d.store_data + index * (sizeof(T) / sizeof(uint32_t)), sizeof(value));
  return value;
}

// Pipeline admission checks the operation before any atomic side effects.
/// @brief Compute the memory value a scalar atomic stores over @p old.
/// @details Operations other than compare-swap ignore the compare value.
template <typename T> T scalar_atomic_result(const ScalarMemState &d, T old) {
  return apply_int_atomic(d.atomic_op, old, scalar_atomic_operand<T>(d, 0),
                          scalar_atomic_operand<T>(d, 1))
      .value();
}

template <typename T> VmAccessOutcome execute_translated_scalar_atomic_rmw(ScalarMemState &d) {
  assert(d.translated.access.has_value());
  if (!d.translated.atomic_loaded) {
    const AtomicLoadResult loaded = d.translated.access->atomic_load(d.addr, sizeof(T));
    if (loaded.outcome != VmAccessOutcome::Complete) {
      return loaded.outcome;
    }
    d.translated.atomic_loaded_value = loaded.value;
    d.translated.atomic_loaded = true;
  }

  // Retain the load across unavailable CAS attempts, as for vector atomics.
  while (true) {
    const T old = static_cast<T>(d.translated.atomic_loaded_value);
    // A failed compare-swap returns the loaded value without writing, as for
    // vector atomics.
    if (d.atomic_op == AtomicOp::CMPSWAP && old != scalar_atomic_operand<T>(d, 1)) {
      std::memcpy(d.response_data, &old, sizeof(old));
      d.translated.atomic_loaded = false;
      return VmAccessOutcome::Complete;
    }
    const T value = scalar_atomic_result(d, old);
    const AtomicCompareExchangeResult exchanged =
        d.translated.access->compare_exchange(d.addr, sizeof(T), old, value);
    if (exchanged.outcome != VmAccessOutcome::Complete) {
      return exchanged.outcome;
    }
    if (exchanged.exchanged) {
      std::memcpy(d.response_data, &old, sizeof(old));
      d.translated.atomic_loaded = false;
      return VmAccessOutcome::Complete;
    }
    d.translated.atomic_loaded_value = exchanged.observed;
  }
}

template <typename T>
VmAccessOutcome execute_cached_scalar_atomic_rmw(ScalarMemState &d, L2Cache &l2, uint32_t vmid) {
  return l2.atomic_rmw(
      d.addr, sizeof(T),
      [&](uint8_t *line, uint32_t offset) {
        const T old = atomic_update<T>(line + offset,
                                       [&](T current) { return scalar_atomic_result(d, current); });
        std::memcpy(d.response_data, &old, sizeof(old));
      },
      vmid);
}

} // namespace

VmAccessOutcome ScalarMemPipeline::initiate_access(Instruction &inst, Wavefront &wf) {
  auto &d = *inst.data_as<ScalarMemState>();
  if (d.atomic_op != AtomicOp::NONE && apply_int_atomic<uint32_t>(d.atomic_op, 0, 0).failed()) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                          "unsupported integer atomic operation");
    return VmAccessOutcome::Malformed;
  }
  if (d.translation_probe) {
    if (d.memviol || !d.load_dword_mask) {
      return VmAccessOutcome::Complete;
    }
    if (wf.address_space()) {
      const auto snapshot = wf.snapshot_vm_access();
      if (!snapshot ||
          snapshot->query_access(d.addr, 1, VmAccessKind::Read) != VmAccessOutcome::Complete ||
          !snapshot->info().legacy_cache_compatible) {
        return VmAccessOutcome::Complete;
      }
    }
    l1_->prefetch_resident(d.addr, wf.process_id());
    return VmAccessOutcome::Complete;
  }
  if (d.memviol) {
    wf.raise_memory_violation("negative scalar buffer offset");
    return VmAccessOutcome::Faulted;
  }
  // A scalar atomic accesses one 4- or 8-byte element and returns it as dwords.
  if (d.atomic_op != AtomicOp::NONE &&
      ((d.elem_size != sizeof(uint32_t) && d.elem_size != sizeof(uint64_t)) ||
       d.num_dwords * sizeof(uint32_t) != d.elem_size)) {
    return VmAccessOutcome::Malformed;
  }
  // Masked loads and returning atomics still write the zero response, without
  // taking a VM snapshot or touching backing memory, including byte and halfword
  // requests. Fully masked stores likewise perform no VM or backing-memory access.
  if (d.load_dword_mask == 0) {
    return VmAccessOutcome::Complete;
  }
  assert(
      (d.atomic_op == AtomicOp::NONE || (~d.load_dword_mask & ((1u << d.num_dwords) - 1)) == 0) &&
      "a scalar atomic's mask covers its whole element or nothing");
  // KFD waves normally carry the queue's address-space handle. Also resolve a
  // VMID-only wave when an ingress handler is installed so a legacy caller
  // cannot reach the local cache path without the alias gate.
  if (wf.address_space() || (has_ingress_handler() && wf.process_id() != 0)) {
    const bool may_refresh_unready =
        d.translated.initialized && d.translated.access && !d.translated.access->info().ready &&
        d.translated.completed_bytes == 0 && d.translated.request_index == 0 &&
        !d.translated.transfer_token.pending();
    if (!d.translated.initialized || may_refresh_unready) {
      d.translated.access = wf.snapshot_vm_access();
      if (!d.translated.access) {
        return VmAccessOutcome::Faulted;
      }
      d.translated.initialized = true;
    }
    if (d.translated.access->info().legacy_cache_compatible && !d.translated.peer_data_route) {
      if (d.translated.access->revoked()) {
        auto refreshed = wf.snapshot_vm_access();
        if (!refreshed || refreshed->revoked()) {
          return VmAccessOutcome::Revoked;
        }
        d.translated.access = std::move(refreshed);
      }
      const VmDataRoute route = classify_scalar_data_route(d, *d.translated.access);
      if (route == VmDataRoute::Faulted) {
        return d.translated.access->revoked() ? VmAccessOutcome::Revoked : VmAccessOutcome::Faulted;
      }
      d.translated.peer_data_route = route == VmDataRoute::Deferred;
      if (d.translated.peer_data_route && d.atomic_op == AtomicOp::NONE &&
          d.elem_size >= sizeof(uint32_t)) {
        for (uint32_t index = 0; index < d.num_dwords; ++index) {
          if ((d.load_dword_mask & (1u << index)) != 0 &&
              d.translated.access->classify_data_route(
                  d.addr + index * sizeof(uint32_t), sizeof(uint32_t),
                  d.is_load ? VmAccessKind::Read : VmAccessKind::Write) == VmDataRoute::Local) {
            d.translated.mixed_local_peer_route = true;
          }
        }
      }
    }
    if (!d.translated.access->info().legacy_cache_compatible || d.translated.peer_data_route) {
      if (d.atomic_op != AtomicOp::NONE) {
        if (d.translated.peer_data_route) {
          return VmAccessOutcome::Faulted;
        }
        return d.elem_size == sizeof(uint32_t) ? execute_translated_scalar_atomic_rmw<uint32_t>(d)
                                               : execute_translated_scalar_atomic_rmw<uint64_t>(d);
      }
      if (d.translated.mixed_local_peer_route) {
        assert(d.elem_size >= sizeof(uint32_t));
        // Keep requester-local words on K$/L2 even when another word uses the
        // deferred peer route. The cursor prevents a completed local store from
        // being replayed while a later peer request is unavailable.
        while (d.translated.request_index < d.num_dwords) {
          const uint32_t index = d.translated.request_index;
          if ((d.load_dword_mask & (1u << index)) == 0) {
            ++d.translated.request_index;
            continue;
          }
          const uint64_t address = d.addr + index * sizeof(uint32_t);
          const auto route = d.translated.access->classify_data_route(
              address, sizeof(uint32_t), d.is_load ? VmAccessKind::Read : VmAccessKind::Write);
          if (route == VmDataRoute::Faulted) {
            return d.translated.access->revoked() ? VmAccessOutcome::Revoked
                                                  : VmAccessOutcome::Faulted;
          }
          VmAccessOutcome outcome;
          if (route == VmDataRoute::Local) {
            if (d.translated.access->revoked()) {
              return VmAccessOutcome::Revoked;
            }
            const MemoryIngressSpan span{address, sizeof(uint32_t),
                                         d.is_load ? VmAccessKind::Read : VmAccessKind::Write};
            auto ingress = admit_ingress(wf.process_id(), *d.translated.access, {&span, 1});
            if (ingress.outcome != VmAccessOutcome::Complete) {
              return ingress.outcome;
            }
            outcome = d.is_load
                          ? l1_->load(address, 1, &d.response_data[index], wf.process_id(),
                                      /*allow_private_batch=*/false, d.mtype)
                          : l1_->store(address, 1, &d.store_data[index], wf.process_id(), d.mtype);
          } else if (d.is_load) {
            outcome = read_translated_with_peer_cache(
                d.translated, wf.process_id(), address,
                {reinterpret_cast<std::byte *>(&d.response_data[index]), sizeof(uint32_t)},
                peer_cache_read_handler_);
          } else {
            outcome = d.translated.access->write(
                address,
                {reinterpret_cast<const std::byte *>(&d.store_data[index]), sizeof(uint32_t)},
                d.translated.completed_bytes, d.translated.transfer_token);
          }
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
          ++d.translated.request_index;
          d.translated.completed_bytes = 0;
        }
        return VmAccessOutcome::Complete;
      }
      if (d.is_load) {
        if (d.elem_size >= 4 && d.load_dword_mask != 0xffff) {
          while (d.translated.request_index < d.num_dwords) {
            const auto index = d.translated.request_index;
            if (d.load_dword_mask & (1u << index)) {
              const auto outcome = read_translated_with_peer_cache(
                  d.translated, wf.process_id(), d.addr + index * sizeof(uint32_t),
                  {reinterpret_cast<std::byte *>(&d.response_data[index]), sizeof(uint32_t)},
                  peer_cache_read_handler_);
              if (outcome != VmAccessOutcome::Complete) {
                return outcome;
              }
            }
            ++d.translated.request_index;
            d.translated.completed_bytes = 0;
          }
        } else if (d.elem_size < 4) {
          uint8_t *bytes = reinterpret_cast<uint8_t *>(d.response_data);
          const VmAccessOutcome outcome = read_translated_with_peer_cache(
              d.translated, wf.process_id(), d.addr,
              std::span<std::byte>(reinterpret_cast<std::byte *>(bytes), d.elem_size),
              peer_cache_read_handler_);
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
          d.response_data[0] = extend_scalar_load(bytes, d.elem_size, d.sign_extend);
        } else {
          const VmAccessOutcome outcome = read_translated_with_peer_cache(
              d.translated, wf.process_id(), d.addr,
              std::span<std::byte>(reinterpret_cast<std::byte *>(d.response_data),
                                   d.num_dwords * sizeof(uint32_t)),
              peer_cache_read_handler_);
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
        }
      } else {
        if (d.load_dword_mask != 0xffff) {
          while (d.translated.request_index < d.num_dwords) {
            const auto index = d.translated.request_index;
            if (d.load_dword_mask & (1u << index)) {
              const auto outcome = d.translated.access->write(
                  d.addr + index * sizeof(uint32_t),
                  {reinterpret_cast<const std::byte *>(&d.store_data[index]), sizeof(uint32_t)},
                  d.translated.completed_bytes, d.translated.transfer_token);
              if (outcome != VmAccessOutcome::Complete) {
                return outcome;
              }
            }
            ++d.translated.request_index;
            d.translated.completed_bytes = 0;
          }
          return VmAccessOutcome::Complete;
        }
        const VmAccessOutcome outcome = d.translated.access->write(
            d.addr,
            std::span<const std::byte>(reinterpret_cast<const std::byte *>(d.store_data),
                                       d.num_dwords * sizeof(uint32_t)),
            d.translated.completed_bytes, d.translated.transfer_token);
        if (outcome != VmAccessOutcome::Complete) {
          return outcome;
        }
      }
      return VmAccessOutcome::Complete;
    }
  }

  const auto admit_local = [&]() -> MemoryIngressAdmission {
    if (!d.translated.access || !has_ingress_handler()) {
      return {};
    }
    const bool atomic = d.atomic_op != AtomicOp::NONE;
    const bool narrow = d.is_load && d.elem_size < sizeof(uint32_t);
    if (d.is_load && !atomic && !narrow && d.load_dword_mask != 0xffff) {
      std::array<MemoryIngressSpan, std::extent_v<decltype(d.response_data)>> spans;
      std::size_t count = 0;
      for (uint32_t i = 0; i < d.num_dwords; ++i) {
        if (d.load_dword_mask & (1u << i)) {
          spans[count++] = {d.addr + i * sizeof(uint32_t), sizeof(uint32_t), VmAccessKind::Read};
        }
      }
      return admit_ingress(wf.process_id(), *d.translated.access, {spans.data(), count});
    }
    const MemoryIngressSpan span{d.addr,
                                 atomic || narrow ? d.elem_size : d.num_dwords * sizeof(uint32_t),
                                 atomic      ? VmAccessKind::Atomic
                                 : d.is_load ? VmAccessKind::Read
                                             : VmAccessKind::Write};
    return admit_ingress(wf.process_id(), *d.translated.access, {&span, 1});
  };
  const MemoryIngressAdmission ingress = admit_local();
  if (ingress.outcome != VmAccessOutcome::Complete) {
    return ingress.outcome;
  }

  if (d.atomic_op != AtomicOp::NONE) {
    // GpuVmAccess rejects and reports scalar atomics not aligned to their access
    // width. VMID 0 reaches physical memory without it, so reject here to match; a
    // misaligned X2 atomic was observed to fault without updating memory on gfx90a.
    if (wf.process_id() == 0 && d.addr % d.elem_size != 0) {
      return VmAccessOutcome::Malformed;
    }
    L2Cache &l2 = *wf.raw_cu().l2();
    return d.elem_size == sizeof(uint32_t)
               ? execute_cached_scalar_atomic_rmw<uint32_t>(d, l2, wf.process_id())
               : execute_cached_scalar_atomic_rmw<uint64_t>(d, l2, wf.process_id());
  }

  if (d.is_load) {
    if (d.load_dword_mask == 0) {
      // Descriptor bounds suppress memory access while preserving zero writeback.
    } else if (d.elem_size < 4) {
      uint8_t bytes[4] = {};
      const VmAccessOutcome outcome = l1_->load_bytes(d.addr, d.elem_size, bytes, wf.process_id(),
                                                      d.mtype, d.request_force_l1_bypass);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      d.response_data[0] = extend_scalar_load(bytes, d.elem_size, d.sign_extend);
    } else if (d.load_dword_mask != 0xffff) {
      for (uint32_t i = 0; i < d.num_dwords; ++i) {
        if (d.load_dword_mask & (1u << i)) {
          const auto outcome =
              l1_->load(d.addr + i * 4, 1, &d.response_data[i], wf.process_id(),
                        /*allow_private_batch=*/false, d.mtype, d.request_force_l1_bypass);
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
        }
      }
    } else {
      auto &cu = wf.raw_cu();
      const bool allow_private_batch =
          GpuVmAccessBatchGuard::active() && !cu.debug_active() && cu.plugin_group().empty();
      const VmAccessOutcome outcome =
          l1_->load(d.addr, d.num_dwords, d.response_data, wf.process_id(), allow_private_batch,
                    d.mtype, d.request_force_l1_bypass);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
  } else {
    if (d.load_dword_mask != 0xffff) {
      while (d.translated.request_index < d.num_dwords) {
        const auto index = d.translated.request_index;
        if (d.load_dword_mask & (1u << index)) {
          const auto outcome =
              l1_->store(d.addr + index * 4, 1, &d.store_data[index], wf.process_id(), d.mtype);
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
        }
        ++d.translated.request_index;
      }
      return VmAccessOutcome::Complete;
    }
    const VmAccessOutcome outcome =
        l1_->store(d.addr, d.num_dwords, d.store_data, wf.process_id(), d.mtype);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
  }
  return VmAccessOutcome::Complete;
}

MemoryAccessCompletion
ScalarMemPipeline::complete_access(Instruction &inst, Wavefront &wf,
                                   const MemoryAccessCompletionFactory & /*take_completion*/) {
  auto &d = *inst.data_as<ScalarMemState>();
  if (!d.is_load) {
    return MemoryAccessCompletion::Complete;
  }
  assert(d.dst_register.width == d.num_dwords);
  // Completion does not emit register callbacks. Revalidate SGPR ownership for
  // the whole tuple once, since the access may have completed after issue.
  if (d.dst_register.storage == ScalarRegisterStorage::SGPR) {
    auto &cu = wf.raw_cu();
    const uint32_t base = wf.sgpr_alloc().base + d.dst_register.index;
    if (cu.owns_sgpr_range(wf, base, d.dst_register.width)) {
      const uint32_t count = std::min<uint32_t>(d.num_dwords, d.dst_register.width);
      for (uint32_t i = 0; i < count; ++i) {
        cu.write_sgpr(base + i, d.response_data[i]);
      }
    }
  } else {
    RegisterAccess registers(wf);
    for (uint32_t i = 0; i < d.num_dwords; ++i) {
      registers.write_scalar_unobserved(d.dst_register, i, d.response_data[i]);
    }
  }
  // Trace: log SMEM load values for debugging.
  util::Logger::vm([&](auto &os) {
    if (wf.wg_id() == 0) {
      static thread_local uint32_t slw_count = 0;
      if (++slw_count <= 100) {
        os << std::format("SMEM complete: addr={:#x} dst={} ndw={} data=[{:#x}", d.addr,
                          d.dst_register.index, d.num_dwords, d.response_data[0]);
        for (uint32_t i = 1; i < d.num_dwords && i < 4; ++i) {
          os << std::format(",{:#x}", d.response_data[i]);
        }
        os << std::format("] wg={}", wf.wg_id());
      }
    }
  });
  return MemoryAccessCompletion::Complete;
}

namespace {

// One mapping selects both scalar-FP dispatch and its evaluator operation.
// Packed 16-bit additions have their own evaluator and are excluded.
std::optional<fp_mode::ScalarAtomicOp> scalar_fp_atomic_operation(AtomicOp op) {
  switch (op) {
  case AtomicOp::FADD:
    return fp_mode::ScalarAtomicOp::FADD;
  case AtomicOp::FMIN:
    return fp_mode::ScalarAtomicOp::FMIN;
  case AtomicOp::FMAX:
    return fp_mode::ScalarAtomicOp::FMAX;
  case AtomicOp::FCMPSWAP:
    return fp_mode::ScalarAtomicOp::FCMPSWAP;
  default:
    return std::nullopt;
  }
}

// Translate the deferred request into the shared ISA floating-point contract.
template <typename Bits>
Bits apply_fp_atomic(const VectorMemState &state, fp_mode::ScalarAtomicOp operation, Bits old_bits,
                     Bits source_bits, Bits compare_bits, uint32_t denorm_mode,
                     bool local = false) {
  return fp_mode::atomic_scalar(operation, old_bits, source_bits, compare_bits, denorm_mode,
                                state.atomic_legacy_minmax, local || state.atomic_source_nan_first,
                                state.atomic_minmax_snan_wins);
}

bool is_packed_add(AtomicOp op) {
  return op == AtomicOp::PK_ADD_F16 || op == AtomicOp::PK_ADD_BF16;
}

uint32_t atomic_source_stride(const VectorMemState &d, const std::vector<uint8_t> &store_data) {
  const bool uses_two_sources = atomic_uses_two_sources(d.atomic_op);
  const uint32_t fallback = uses_two_sources ? d.elem_size * 2 : d.elem_size;
  if (d.wf_size == 0 || store_data.empty()) {
    return fallback;
  }

  const size_t per_lane = store_data.size() / d.wf_size;
  return per_lane == 0 ? fallback : static_cast<uint32_t>(per_lane);
}

bool all_elements_use_lane_mask(std::span<const uint64_t> element_lane_masks, uint64_t lane_mask,
                                uint32_t num_elems) {
  if (element_lane_masks.empty()) {
    return true;
  }
  assert(element_lane_masks.size() == num_elems);
  (void)num_elems;
  return std::ranges::all_of(element_lane_masks,
                             [lane_mask](uint64_t mask) { return mask == lane_mask; });
}

uint64_t fully_valid_lane_mask(std::span<const uint64_t> element_lane_masks, uint64_t lane_mask) {
  uint64_t full_lane_mask = lane_mask;
  for (uint64_t element_mask : element_lane_masks) {
    full_lane_mask &= element_mask;
  }
  return full_lane_mask;
}

struct BufferElementChunk {
  uint64_t address;
  uint32_t size;
};

BufferElementChunk buffer_element_chunk(const VectorMemState &d, unsigned lane, uint32_t offset,
                                        uint32_t remaining, uint32_t addr_stride,
                                        uint32_t addr_base_offset) {
  const uint64_t base = d.per_lane_addr[lane];
  if (!addr_stride) {
    return {base + offset, remaining};
  }
  const uint32_t unit = d.scratch_swizzle_unit;
  const uint32_t first = (base - addr_base_offset) % unit;
  const uint32_t logical = first + offset;
  return {base - first + (logical / unit) * uint64_t{addr_stride} + logical % unit,
          std::min(remaining, unit - logical % unit)};
}

void append_translated_requests(uint64_t cpu_flags, VectorMemState &d, uint64_t lane_mask,
                                bool swizzled, MemoryTransactionPolicy transactions,
                                bool split_pages = false) {
  const uint32_t stride = d.num_elems * d.elem_size;
  auto append = [&](uint64_t address, uint32_t data_offset, uint32_t size) {
    // Preserve transport batching for the compatibility/default model. A
    // backend may observe a larger span together; forcing a DMA per 128 bytes
    // would add transport round trips without strengthening its contract.
    if (!split_pages && transactions.bytes() == MemoryTransactionPolicy{}.bytes()) {
      d.translated.requests.push_back(
          {.address = address, .data_offset = data_offset, .size = size});
      return;
    }
    while (size) {
      uint32_t chunk = size;
      if (transactions.bytes() != MemoryTransactionPolicy{}.bytes()) {
        chunk = transactions.chunk_size(address, chunk);
      }
      if (split_pages) {
        chunk = std::min<uint32_t>(chunk, IdentityAddressSpaceTranslator::kPageSize -
                                              address % IdentityAddressSpaceTranslator::kPageSize);
      }
      d.translated.requests.push_back(
          {.address = address, .data_offset = data_offset, .size = chunk});
      address += chunk;
      data_offset += chunk;
      size -= chunk;
    }
  };

  if (d.bvh && d.bvh->pair) {
    for (unsigned i = 0; i < 2; ++i) {
      bvh_node_fetch(d, i, lane_mask).visit_ranges([&](unsigned lane, MemoryByteRange range) {
        append(range.address, (i * d.wf_size + lane) * 128, range.bytes);
      });
    }
    return;
  }

  if (d.graphics_sample) {
    // Preflight and transfer the contributing texels in their tap-major response layout.
    const auto &sample = *d.graphics_sample;
    for (uint32_t tap = 0; tap < sample.tap_count; ++tap) {
      const auto &request = sample.taps[tap];
      for (uint64_t lanes = request.lane_mask & lane_mask; lanes; lanes &= lanes - 1) {
        const uint32_t lane = std::countr_zero(lanes);
        append(request.addresses[lane], (tap * d.wf_size + lane) * d.elem_size, d.elem_size);
      }
    }
    return;
  }

  auto append_run = [&](const CoalescedLaneRun &run) {
    if (run.lane_ordered) {
      append(run.address, run.first_lane * stride, run.size);
      return true;
    }
    // Reordered runs fit one transaction, and the transaction divides a page.
    // KFD preflight therefore assigns one route to the whole gathered request.
    assert(!split_pages || run.size <= IdentityAddressSpaceTranslator::kPageSize -
                                           run.address % IdentityAddressSpaceTranslator::kPageSize);
    const uint32_t offset = d.translated.reordered_data.size();
    d.translated.reordered_data.resize(offset + run.size);
    d.translated.requests.push_back({.address = run.address,
                                     .data_offset = offset,
                                     .size = run.size,
                                     .reordered_lane_mask = run.lane_mask});
    if (!d.is_load) {
      gather_lane_run(run.address, run.lane_mask, run.size, d.per_lane_addr.data(),
                      d.store_data.data(), stride, d.translated.reordered_data.data() + offset);
    }
    return true;
  };

  if (swizzled && d.scratch_addr_stride != 0) {
    d.for_each_swizzled_span(lane_mask, append);
    return;
  }

  if (!all_elements_use_lane_mask(d.element_lane_masks.view(), lane_mask, d.num_elems)) {
    const uint64_t full_lane_mask = fully_valid_lane_mask(d.element_lane_masks.view(), lane_mask);
    for_each_coalesced_lane_run(cpu_flags, d.per_lane_addr.data(), full_lane_mask, d.wf_size,
                                stride, transactions, append_run);
    for (uint32_t elem = 0; elem < d.num_elems; ++elem) {
      uint64_t mask = d.element_lane_masks[elem] & lane_mask & ~full_lane_mask;
      while (mask) {
        const uint32_t lane = std::countr_zero(mask);
        mask &= mask - 1;
        append(d.per_lane_addr[lane] + static_cast<uint64_t>(elem) * d.elem_size,
               lane * stride + elem * d.elem_size, d.elem_size);
      }
    }
    return;
  }

  for_each_coalesced_lane_run(cpu_flags, d.per_lane_addr.data(), lane_mask, d.wf_size, stride,
                              transactions, append_run);
}

VmAccessOutcome
read_translated_with_peer_cache(TranslatedMemoryProgress &progress, uint32_t process_id,
                                uint64_t address, std::span<std::byte> bytes,
                                const MemoryPipeline::PeerCacheReadHandler &peer_cache_read) {
  assert(progress.access.has_value());
  if (!peer_cache_read) {
    return progress.access->read(address, bytes, progress.completed_bytes, progress.transfer_token);
  }
  const auto probeable_system_span = [&](uint64_t at, std::size_t size) {
    if (progress.peer_data_route) {
      return true;
    }
    if (progress.access->info().legacy_cache_compatible || size == 0) {
      return false;
    }
    const VmTranslationResult translated =
        progress.access->query_translation(at, size, VmAccessKind::Read);
    return translated && translated.translation.domain == VmMemoryDomain::System &&
           translated.translation.contiguous_bytes >= size;
  };
  if (progress.completed_bytes == 0 && !progress.transfer_token.pending() &&
      probeable_system_span(address, bytes.size()) &&
      peer_cache_read(process_id, *progress.access, address, bytes, nullptr)) {
    progress.completed_bytes = bytes.size();
    return VmAccessOutcome::Complete;
  }

  std::shared_ptr<const PendingCacheFill> fill;
  const VmAccessOutcome outcome = progress.access->read_for_cache(
      address, bytes, progress.completed_bytes, progress.transfer_token, fill);
  if (fill) {
    // A synchronous prefix may also have completed in this call.
    const size_t start = progress.completed_bytes - fill->size;
    (void)peer_cache_read(process_id, *progress.access, address + start,
                          bytes.subspan(start, fill->size), fill.get());
  }
  return outcome;
}

VmAccessOutcome
execute_translated_transfer(VectorMemState &d, uint32_t process_id,
                            const MemoryPipeline::PeerCacheReadHandler &peer_cache_read,
                            L1VectorCache *local_cache,
                            const MemoryPipeline::IngressHandler &ingress_handler) {
  assert(d.translated.access.has_value());
  while (d.translated.request_index < d.translated.requests.size()) {
    const TranslatedMemoryRequest &request = d.translated.requests[d.translated.request_index];
    VmAccessOutcome outcome = VmAccessOutcome::Malformed;
    uint8_t *data = request.reordered_lane_mask ? d.translated.reordered_data.data()
                    : d.is_load                 ? d.response_data.data()
                                                : d.store_data.data();
    if (d.translated.peer_data_route && request.route == VmDataRoute::Local) {
      if (d.translated.access->revoked()) {
        return VmAccessOutcome::Revoked;
      }
      const MemoryIngressSpan span{request.address, request.size,
                                   d.is_load ? VmAccessKind::Read : VmAccessKind::Write};
      auto ingress = ingress_handler ? ingress_handler(process_id, *d.translated.access, {&span, 1})
                                     : MemoryIngressAdmission{};
      if (ingress.outcome != VmAccessOutcome::Complete) {
        return ingress.outcome;
      }
      const uint64_t address = request.address;
      if (d.is_load) {
        outcome =
            local_cache->load(&address, 1, request.size, 1, data + request.data_offset, d.mtype,
                              d.non_temporal, d.request_force_l1_bypass, 1, process_id);
      } else {
        outcome = local_cache->store(&address, 1, request.size, 1, data + request.data_offset,
                                     d.mtype, d.non_temporal, 1, process_id);
      }
    } else if (d.is_load) {
      std::span<std::byte> result(reinterpret_cast<std::byte *>(data + request.data_offset),
                                  request.size);
      const uint32_t line_offset = L1VectorCache::CacheStore::line_offset(request.address);
      const bool one_line = request.size <= L1VectorCache::LINE_SIZE - line_offset;
      const auto local_line =
          local_cache != nullptr && one_line && d.translated.completed_bytes == 0 &&
                  !d.translated.transfer_token.pending() &&
                  d.translated.access->supports_translated_local_cache()
              ? query_translated_local_line(
                    *d.translated.access, L1VectorCache::CacheStore::line_address(request.address),
                    L1VectorCache::LINE_SIZE, d.mtype)
              : std::nullopt;
      if (local_line) {
        outcome = local_cache->load_translated_local(
            *d.translated.access, request.address,
            {reinterpret_cast<uint8_t *>(result.data()), result.size()}, d.mtype, d.non_temporal,
            d.request_force_l1_bypass);
        if (outcome == VmAccessOutcome::Complete) {
          d.translated.completed_bytes = request.size;
        }
      } else {
        outcome = read_translated_with_peer_cache(d.translated, process_id, request.address, result,
                                                  peer_cache_read);
      }
    } else {
      outcome = d.translated.access->write(
          request.address,
          std::span<const std::byte>(
              reinterpret_cast<const std::byte *>(data + request.data_offset), request.size),
          d.translated.completed_bytes, d.translated.transfer_token);
    }
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    if (d.is_load && request.reordered_lane_mask) {
      const uint32_t stride = d.num_elems * d.elem_size;
      scatter_lane_run(request.address, request.reordered_lane_mask, request.size,
                       d.per_lane_addr.data(), data + request.data_offset, stride,
                       d.response_data.data());
    }
    ++d.translated.request_index;
    d.translated.completed_bytes = 0;
  }
  return VmAccessOutcome::Complete;
}

VmAccessOutcome execute_translated_atomic_rmw(VectorMemState &d, uint64_t lane_mask) {
  if (d.atomic_op == AtomicOp::APPEND || d.atomic_op == AtomicOp::CONSUME ||
      d.atomic_op == AtomicOp::BARRIER_ARRIVE) {
    return VmAccessOutcome::Malformed;
  }

  const uint32_t width = d.elem_size;
  d.response_data.resize(d.wf_size * width);
  const bool uses_two_sources = atomic_uses_two_sources(d.atomic_op);
  const uint32_t source_stride = atomic_source_stride(d, d.store_data);
  const std::optional<fp_mode::ScalarAtomicOp> fp_operation =
      scalar_fp_atomic_operation(d.atomic_op);

  assert(d.translated.access.has_value());
  for (uint32_t lane = d.translated.atomic_lane; lane < d.wf_size; ++lane) {
    if (!(lane_mask & (uint64_t{1} << lane))) {
      continue;
    }

    if (!d.translated.atomic_loaded) {
      const AtomicLoadResult loaded =
          d.translated.access->atomic_load(d.per_lane_addr[lane], width);
      if (loaded.outcome != VmAccessOutcome::Complete) {
        d.translated.atomic_lane = lane;
        return loaded.outcome;
      }
      d.translated.atomic_loaded_value = loaded.value;
      d.translated.atomic_loaded = true;
    }

    while (true) {
      const uint64_t old_value = d.translated.atomic_loaded_value;
      uint64_t new_value = old_value;
      uint64_t compare_value = 0;
      if (width == sizeof(uint32_t)) {
        const uint32_t old32 = static_cast<uint32_t>(old_value);
        uint32_t source = 0;
        uint32_t compare = 0;
        std::memcpy(&source, &d.store_data[lane * source_stride], sizeof(source));
        if (uses_two_sources) {
          std::memcpy(&compare, &d.store_data[lane * source_stride + sizeof(source)],
                      sizeof(compare));
        }
        compare_value = compare;
        new_value =
            is_packed_add(d.atomic_op)
                ? fp_mode::atomic_add_packed_16(old32, source, d.atomic_op == AtomicOp::PK_ADD_BF16,
                                                3, d.atomic_source_nan_first)
            : fp_operation
                ? apply_fp_atomic(d, *fp_operation, old32, source, compare, d.atomic_denorm_mode)
                : apply_int_atomic(d.atomic_op, old32, source, compare).value();
      } else if (width == sizeof(uint64_t)) {
        uint64_t source = 0;
        uint64_t compare = 0;
        std::memcpy(&source, &d.store_data[lane * source_stride], sizeof(source));
        if (uses_two_sources) {
          std::memcpy(&compare, &d.store_data[lane * source_stride + sizeof(source)],
                      sizeof(compare));
        }
        compare_value = compare;
        new_value = fp_operation
                        ? apply_fp_atomic(d, *fp_operation, old_value, source, compare,
                                          d.atomic_denorm_mode)
                        : apply_int_atomic(d.atomic_op, old_value, source, compare).value();
      } else {
        return VmAccessOutcome::Malformed;
      }

      if (d.atomic_op == AtomicOp::CMPSWAP && old_value != compare_value) {
        std::memcpy(&d.response_data[lane * width], &old_value, width);
        break;
      }

      const AtomicCompareExchangeResult exchanged =
          d.translated.access->compare_exchange(d.per_lane_addr[lane], width, old_value, new_value);
      if (exchanged.outcome != VmAccessOutcome::Complete) {
        d.translated.atomic_lane = lane;
        return exchanged.outcome;
      }
      if (exchanged.exchanged) {
        std::memcpy(&d.response_data[lane * width], &old_value, width);
        break;
      }
      d.translated.atomic_loaded_value = exchanged.observed;
    }
    d.translated.atomic_loaded = false;
    d.translated.atomic_lane = lane + 1;
  }
  return VmAccessOutcome::Complete;
}

/// @brief Perform a per-lane atomic RMW through L2.
///
/// Applies the operation to the backing word through L2's backing-memory atomic
/// path with atomic_update(), so it is atomic against host atomics on the same
/// word. The device coherence epoch makes cached L1/L2 lines stale at the atomic
/// boundary. Old values are stored in response_data for GLC return.
/// Keep the backing page allocation scratch space off the stack of ordinary loads and stores.
RJ_NOINLINE VmAccessOutcome execute_atomic_rmw(
    VectorMemState &d, L2Cache *l2, uint32_t vmid, uint64_t lane_mask,
    const GlobalMemPipeline::PreparedAtomicBoundaryHandler &prepared_boundary_handler) {
  const uint32_t esz = d.elem_size;
  d.response_data.resize(d.wf_size * esz);
  const bool uses_two_sources = atomic_uses_two_sources(d.atomic_op);
  const uint32_t src_stride = atomic_source_stride(d, d.store_data);
  const std::optional<fp_mode::ScalarAtomicOp> fp_operation =
      scalar_fp_atomic_operation(d.atomic_op);

  if (lane_mask == 0) {
    return VmAccessOutcome::Complete;
  }
  // A retry keeps completed lanes but must not reuse a retired VM generation.
  const auto vm_access = l2->snapshot_atomic_access(vmid);
  if (prepared_boundary_handler && vmid != 0) {
    // KFD may admit a dispatch-pinned access with a different cache identity
    // from L2's ordinary VMID snapshot. Both must still name the same binding
    // generation before the prepared cache boundary can publish any bytes.
    if (!d.translated.access || !vm_access || d.translated.access->info().vmid != vmid ||
        vm_access->info().vmid != vmid ||
        d.translated.access->cache_namespace() != vm_access->cache_namespace()) {
      return VmAccessOutcome::Revoked;
    }
  }
  for (uint32_t lane = d.translated.atomic_lane; lane < d.wf_size; ++lane) {
    if (!(lane_mask & (uint64_t{1} << lane))) {
      continue;
    }
    // A terminal failure on the admitted view must reach the fault sink, as a
    // load's does: halting the queue without the memory event leaves the
    // runtime waiting on a dispatch that will never complete.
    const VmAccessOutcome outcome =
        prepared_boundary_handler && vmid != 0
            ? d.translated.access->probe(d.per_lane_addr[lane], esz, VmAccessKind::Atomic)
            : l2->preflight_atomic_access(d.per_lane_addr[lane], esz, vmid);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    if (prepared_boundary_handler && vmid != 0) {
      // Use the retained L2 view that will perform the RMW. The admitted view
      // above reports only when it fails, so this stays the single report for
      // a lane it admits.
      const VmAccessOutcome l2_outcome =
          vm_access->admit_access(d.per_lane_addr[lane], esz, VmAccessKind::Atomic).outcome;
      if (l2_outcome != VmAccessOutcome::Complete) {
        return l2_outcome;
      }
    }
  }
  std::optional<DeviceCacheMaintenanceLease> prepared_boundary;
  std::optional<DeviceCacheCoherence::AtomicBoundary> legacy_boundary;
  if (prepared_boundary_handler) {
    auto prepared = prepared_boundary_handler(vmid);
    if (prepared.failed()) {
      return VmAccessOutcome::Revoked;
    }
    if (prepared.value()) {
      if (prepared.value()->outcome == CacheMaintenanceOutcome::Retry) {
        return VmAccessOutcome::Unavailable;
      }
      prepared_boundary.emplace(std::move(prepared.value()->lease));
    }
    if (prepared_boundary &&
        !prepared_boundary->prepared_atomic_boundary_for(l2->coherence_domain().get())) {
      return VmAccessOutcome::Malformed;
    }
    if (!prepared_boundary && vmid != 0) {
      return VmAccessOutcome::Revoked;
    }
  }
  if (!prepared_boundary) {
    legacy_boundary.emplace(l2->coherence_domain()->acquire_atomic_boundary());
    if (legacy_boundary->outcome() != VmAccessOutcome::Complete) {
      return legacy_boundary->outcome();
    }
  }

  // Reuse the vector's cache-coherence boundary; each backing update remains atomic.
  auto mutation = [&](uint32_t lane, uint8_t *line_data, uint32_t offset) {
    if (esz == 4) {
      uint32_t src_val = 0, cmp_val = 0;
      std::memcpy(&src_val, &d.store_data[lane * src_stride], 4);
      if (uses_two_sources) {
        std::memcpy(&cmp_val, &d.store_data[lane * src_stride + 4], 4);
      }
      const uint32_t old_val = atomic_update<uint32_t>(line_data + offset, [&](uint32_t current) {
        if (is_packed_add(d.atomic_op)) {
          return fp_mode::atomic_add_packed_16(current, src_val,
                                               d.atomic_op == AtomicOp::PK_ADD_BF16,
                                               /*denorm_mode=*/3, d.atomic_source_nan_first);
        }
        if (fp_operation) {
          return apply_fp_atomic(d, *fp_operation, current, src_val, cmp_val, d.atomic_denorm_mode);
        }
        return apply_int_atomic(d.atomic_op, current, src_val, cmp_val).value();
      });
      std::memcpy(&d.response_data[lane * 4], &old_val, 4);
    } else if (esz == 8) {
      uint64_t src_val = 0, cmp_val = 0;
      std::memcpy(&src_val, &d.store_data[lane * src_stride], 8);
      if (uses_two_sources) {
        std::memcpy(&cmp_val, &d.store_data[lane * src_stride + 8], 8);
      }
      const uint64_t old_val = atomic_update<uint64_t>(line_data + offset, [&](uint64_t current) {
        return fp_operation ? apply_fp_atomic(d, *fp_operation, current, src_val, cmp_val,
                                              d.atomic_denorm_mode)
                            : apply_int_atomic(d.atomic_op, current, src_val, cmp_val).value();
      });
      std::memcpy(&d.response_data[lane * 8], &old_val, 8);
    }
  };
  uint32_t next_lane = d.translated.atomic_lane;
  const auto execute_lanes = [&](const auto &boundary) {
    return l2->atomic_rmw_lanes(boundary,
                                std::span<const uint64_t>(d.per_lane_addr.data(), d.wf_size),
                                lane_mask, esz, mutation, vmid, vm_access, next_lane);
  };
  const VmAccessOutcome outcome =
      prepared_boundary ? execute_lanes(*prepared_boundary) : execute_lanes(*legacy_boundary);
  d.translated.atomic_lane = next_lane;
  return outcome;
}

/// @brief Perform a per-lane atomic RMW on LDS memory.
/// @details `arrival_observer`, when set, is the issuing wave of a barrier
/// arrive whose arrivals a plugin observes; each lane's arrival is reported to
/// it once the cell is updated.
void execute_lds_atomic_rmw(VectorMemState &d, Lds *lds,
                            const std::array<uint64_t, 64> &per_lane_addr,
                            const std::vector<uint8_t> &store_data,
                            std::vector<uint8_t> &response_data, uint64_t lane_mask,
                            Wavefront *arrival_observer) {
  const uint32_t esz = d.elem_size;
  response_data.resize(d.wf_size * esz);
  const bool uses_two_sources = atomic_uses_two_sources(d.atomic_op);
  const uint32_t src_stride = atomic_source_stride(d, store_data);
  const std::optional<fp_mode::ScalarAtomicOp> fp_operation =
      scalar_fp_atomic_operation(d.atomic_op);

  if (d.atomic_op == AtomicOp::APPEND || d.atomic_op == AtomicOp::CONSUME) {
    uint32_t addr = 0;
    bool any_lane = false;
    for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
      if (lane_mask & (1ULL << lane)) {
        addr = static_cast<uint32_t>(per_lane_addr[lane]);
        any_lane = true;
        break;
      }
    }
    if (!any_lane) {
      return;
    }

    const uint32_t old_val = lds->read32(addr);
    const uint32_t active_count = static_cast<uint32_t>(std::popcount(lane_mask));
    for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
      if (!(lane_mask & (1ULL << lane))) {
        continue;
      }
      // Both operations broadcast the pre-operation counter to active lanes.
      std::memcpy(&response_data[lane * 4], &old_val, 4);
    }
    const uint32_t new_val =
        d.atomic_op == AtomicOp::APPEND ? old_val + active_count : old_val - active_count;
    lds->write32(addr, new_val);
    return;
  }

  for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
    if (!(lane_mask & (1ULL << lane))) {
      continue;
    }

    auto addr = static_cast<uint32_t>(per_lane_addr[lane]);

    if (d.ds_src2) {
      const uint32_t src = static_cast<uint32_t>(d.ds2_per_lane_addr[lane]);
      const bool zero = d.ds2_oob_lane_mask & (uint64_t{1} << lane);
      // Read both locations at issue, including updates by earlier lanes.
      auto apply = [&](auto old, auto operand) {
        using Bits = decltype(old);
        return fp_operation ? apply_fp_atomic(d, *fp_operation, old, operand, Bits{0},
                                              d.atomic_lds_denorm_mode, /*local=*/true)
                            : apply_int_atomic(d.atomic_op, old, operand, Bits{0}).value();
      };
      if (esz == 4) {
        lds->write32(addr, apply(lds->read32(addr), zero ? uint32_t{0} : lds->read32(src)));
      } else {
        lds->write64(addr, apply(lds->read64(addr), zero ? uint64_t{0} : lds->read64(src)));
      }
      continue;
    }
    if (esz == 4) {
      uint32_t old_val = lds->read32(addr);
      uint32_t new_val;
      if (is_packed_add(d.atomic_op)) {
        uint32_t src_val;
        std::memcpy(&src_val, &store_data[lane * src_stride], 4);
        new_val =
            fp_mode::atomic_add_packed_16(old_val, src_val, d.atomic_op == AtomicOp::PK_ADD_BF16,
                                          d.packed_denorm_mode, /*source_first=*/true);
      } else if (fp_operation) {
        uint32_t source_bits = 0, compare_bits = 0;
        std::memcpy(&source_bits, &store_data[lane * src_stride], 4);
        if (uses_two_sources) {
          std::memcpy(&compare_bits, &store_data[lane * src_stride + 4], 4);
        }
        new_val = apply_fp_atomic(d, *fp_operation, old_val, source_bits, compare_bits,
                                  d.atomic_lds_denorm_mode,
                                  /*local=*/true);
      } else {
        uint32_t src_val = 0, cmp_val = 0;
        std::memcpy(&src_val, &store_data[lane * src_stride], 4);
        if (uses_two_sources) {
          std::memcpy(&cmp_val, &store_data[lane * src_stride + 4], 4);
        }
        new_val = apply_int_atomic(d.atomic_op, old_val, src_val, cmp_val).value();
      }
      lds->write32(addr, new_val);
      std::memcpy(&response_data[lane * 4], &old_val, 4);
    } else if (esz == 8) {
      uint64_t old_val = lds->read64(addr);
      uint64_t new_val;
      bool completes_phase = false;
      if (d.atomic_op == AtomicOp::BARRIER_ARRIVE) {
        // The returning DS instruction supplies UPDATE_VAL.b32 in the low DWORD
        // of DATA0. An asynchronous arrival has a fixed update of one.
        uint32_t update = 1;
        if (store_data.size() >= lane * src_stride + sizeof(update)) {
          std::memcpy(&update, &store_data[lane * src_stride], sizeof(update));
        }
        new_val = lds_barrier_cell_update_arrive(old_val, update);
        completes_phase = lds_barrier_cell_arrive_completes_phase(old_val, update);
      } else if (fp_operation) {
        uint64_t source_bits = 0, compare_bits = 0;
        std::memcpy(&source_bits, &store_data[lane * src_stride], 8);
        if (uses_two_sources) {
          std::memcpy(&compare_bits, &store_data[lane * src_stride + 8], 8);
        }
        new_val = apply_fp_atomic(d, *fp_operation, old_val, source_bits, compare_bits,
                                  d.atomic_lds_denorm_mode,
                                  /*local=*/true);
      } else {
        uint64_t src_val = 0, cmp_val = 0;
        std::memcpy(&src_val, &store_data[lane * src_stride], 8);
        if (uses_two_sources) {
          std::memcpy(&cmp_val, &store_data[lane * src_stride + 8], 8);
        }
        new_val = apply_int_atomic(d.atomic_op, old_val, src_val, cmp_val).value();
      }
      lds->write64(addr, new_val);
      std::memcpy(&response_data[lane * 8], &old_val, 8);
      // Each arrival is reported with the cell already updated. Of the two
      // barrier arrives, the one on ASYNCcnt is the async form.
      if (arrival_observer) {
        using Source = LdsBarrierArrivalObservation::Source;
        arrival_observer->cu().report_lds_barrier_arrival(
            {.source = d.wait_counter_type == WaitCounterType::ASYNCCNT ? Source::AsyncDsAtomic
                                                                        : Source::DsAtomic,
             .cell_address = static_cast<uint32_t>(addr),
             .old_state = old_val,
             .new_state = new_val,
             .phase_completed = completes_phase});
      }
    }
  }
}

class DsAddressWindow {
public:
  uint64_t base, end;
  uint32_t alignment_mask;
  bool contains(uint64_t address, uint64_t bytes) const {
    return !(address & alignment_mask) && address >= base && address < end &&
           bytes <= end - address;
  }
};

DsAddressWindow ds_address_window(const VectorMemState &data, const Wavefront &wf,
                                  uint64_t backing_size) {
  if (data.gds) {
    return {0, backing_size, 0};
  }
  const uint64_t base = data.ds_base(wf.lds_base());
  const uint64_t size = data.gds_m0 ? *data.gds_m0 & 0xffffu : wf.lds_size();
  const uint64_t end = data.flat_local_allocation_end.value_or(base + size);
  const uint32_t alignment =
      data.gds_m0 && data.atomic_op != AtomicOp::NONE ? data.elem_size - 1 : 0;
  return {base, std::min(end, backing_size), alignment};
}

// Keep the shared loop separate so GCC can vectorize it even on routed issue.
RJ_NOINLINE bool dense_ds_payloads_fit(std::span<const uint64_t> addresses, uint32_t bytes_per_lane,
                                       uint64_t base, uint64_t end) {
  if (end < base || bytes_per_lane > end - base) {
    return false;
  }
  // Check all complete payloads before any writes. The general path handles
  // partial granules and grows the backing if a store needs it.
  const uint64_t limit = end - base - bytes_per_lane;
  // Match the address width so the compiler can reduce comparisons without
  // packing each vector of results down to bytes.
  uint64_t invalid = 0;
  for (uint64_t address : addresses) {
    invalid |= address - base > limit;
  }
  return invalid == 0;
}

// Native DS addresses have already been calculated and routed by the instruction.
// Read complete lane payloads directly into private register storage on writeback.
template <unsigned Words>
void load_dense_lds(ComputeUnitCore &cu, uint32_t dst, const uint8_t *lds,
                    std::span<const uint64_t> addresses) {
  std::array<uint32_t *, Words> regs;
  for (unsigned r = 0; r < Words; ++r) {
    regs[r] = reinterpret_cast<uint32_t *>(cu.raw_vgpr_data(dst + r));
  }
  if constexpr (Words == 4) {
    rj_internal_array_gather_b128(cu.host_cpu_flags(), regs.data(), lds, addresses.data(),
                                  static_cast<int>(addresses.size()));
    return;
  }
  for (size_t lane = 0; lane < addresses.size(); ++lane) {
    for (unsigned r = 0; r < Words; ++r) {
      std::memcpy(regs[r] + lane, lds + addresses[lane] + r * sizeof(uint32_t), sizeof(uint32_t));
    }
  }
}

bool try_complete_dense_lds_load(Instruction &inst, Wavefront &wf, ComputeUnitCore &cu) {
  auto &d = *inst.data_as<VectorMemState>();
  if (!d.is_load || d.tag() != LOCAL_MEM ||
      inst.amdgpu_memory_addressing() != MemoryAddressing::Lds || d.atomic_op != AtomicOp::NONE ||
      d.transpose || d.gds || d.gds_m0 || d.ordered_count || d.lds_stack_inputs || d.ds_memviol ||
      d.flat_dds_lane_mask || d.flat_local_lane_mask || d.flat_local_oob_lane_mask ||
      d.ds_oob_lane_mask || d.lane_mask != vgpr_writeback::prefix(wf.wf_size()) ||
      d.exec_mask != d.lane_mask) {
    return false;
  }
  // Other writeback formats have additional status, conversion or destination effects.
  if (d.is_block_transfer || d.lds_dst || d.buffer_components || d.buffer_missing_lanes ||
      d.texel_status || d.image_status || d.bvh) {
    return false;
  }
  const auto format =
      vgpr_writeback::format_of(d.elem_size, d.num_elems, d.sign_extend, d.d16_hi, d.d16_lo);
  if (!format || format->elem_size != 4 || format->num_elems == 3) {
    return false;
  }

  const uint32_t words = format->num_elems;
  // Dual loads write consecutive B32 or B64 results. Leave coalesced
  // accesses and any clipped lanes to the ordinary completion path.
  if (d.ds2_active &&
      (d.num_elems != 1 || words > 2 || d.ds2_dst_reg_base != d.dst_reg_base + words ||
       d.ds2_oob_lane_mask || !d.has_second_ds_address(cu.arch(), d.lane_mask))) {
    return false;
  }
  const uint32_t total_words = d.ds2_active ? 2 * words : words;
  if (!cu.owns_vgpr_range(wf, d.dst_reg_base, total_words) ||
      wf.overlaps_shared_vgprs(d.dst_reg_base, total_words)) {
    return false;
  }
  const auto &lds = wf.lds();
  const auto window = ds_address_window(d, wf, lds.size_bytes());
  const auto backing = lds.materialized_prefix();
  const auto addresses = std::span(d.per_lane_addr).first(wf.wf_size());
  const auto second = std::span(d.ds2_per_lane_addr).first(wf.wf_size());
  const uint64_t end = std::min<uint64_t>(window.end, backing.size());
  const uint32_t bytes = words * sizeof(uint32_t);
  if (window.end > UINT32_MAX || !dense_ds_payloads_fit(addresses, bytes, window.base, end) ||
      (d.ds2_active && !dense_ds_payloads_fit(second, bytes, window.base, end))) {
    return false;
  }

  d.wf_size = wf.wf_size();
  d.wg_id = wf.wg_id();
  d.wf_id = wf.wf_id();
  if (words == 4) {
    load_dense_lds<4>(cu, d.dst_reg_base, backing.data(), addresses);
  } else if (words == 2) {
    load_dense_lds<2>(cu, d.dst_reg_base, backing.data(), addresses);
    if (d.ds2_active) {
      load_dense_lds<2>(cu, d.ds2_dst_reg_base, backing.data(), second);
    }
  } else {
    load_dense_lds<1>(cu, d.dst_reg_base, backing.data(), addresses);
    if (d.ds2_active) {
      load_dense_lds<1>(cu, d.ds2_dst_reg_base, backing.data(), second);
    }
  }
  return true;
}

constexpr unsigned kMinimumDsRun = 8;

// Quickly reject scattered lanes before checking every address in the run.
bool may_start_ds_run(const uint64_t *addresses, uint32_t stride) {
  constexpr uint64_t last = kMinimumDsRun - 1;
  return addresses[1] == addresses[0] + stride && addresses[last] == addresses[0] + last * stride;
}

// Find a lane-ordered transfer that fits in the current workgroup window.
unsigned contiguous_ds_lanes(uint64_t cpu_flags, const uint64_t *addresses, uint64_t active,
                             uint32_t stride, uint64_t available) {
  constexpr uint64_t mask = (uint64_t{1} << kMinimumDsRun) - 1;
  if (stride == 0 || (active & mask) != mask || !may_start_ds_run(addresses, stride)) {
    return 1;
  }
  unsigned count = std::countr_one(active);
  if (uint64_t{count} * stride > available) {
    count = static_cast<unsigned>(available / stride);
  }
  if (count < kMinimumDsRun) {
    return 1;
  }
  const unsigned prefix = rj_internal_array_strided_prefix_u64(cpu_flags, addresses, count, stride);
  return prefix < kMinimumDsRun ? 1 : std::bit_floor(prefix);
}

} // namespace

bool Lds::try_dense_transfer(uint64_t cpu_flags, std::span<const uint64_t> addresses,
                             uint32_t bytes_per_lane, uint64_t base, uint64_t end, uint8_t *dst,
                             const uint8_t *src) {
  assert(addresses.size() == 32 || addresses.size() == 64);
  assert((dst != nullptr) != (src != nullptr));
  end = std::min<uint64_t>(end, materialized_bytes_);
  if (end < base || bytes_per_lane == 0 || bytes_per_lane > end - base) {
    return false;
  }

  const uint64_t first = addresses.front();
  const uint64_t bytes = uint64_t{addresses.size()} * bytes_per_lane;
  // All lanes are active. A prefix shorter than the whole wave cannot use
  // the single memcpy, so no partial-run rounding or clipping is needed.
  const int count = static_cast<int>(addresses.size());
  if (addresses.back() == first + bytes - bytes_per_lane && first >= base && first < end &&
      bytes <= end - first && may_start_ds_run(addresses.data(), bytes_per_lane) &&
      rj_internal_array_strided_prefix_u64(cpu_flags, addresses.data(), count, bytes_per_lane) ==
          count) {
    if (dst) {
      std::memcpy(dst, data_.get() + first, bytes);
    } else {
      std::memcpy(data_.get() + first, src, bytes);
    }
    return true;
  }

  if (!dense_ds_payloads_fit(addresses, bytes_per_lane, base, end)) {
    return false;
  }

  const auto transfer = [&]<unsigned Bytes>() {
    auto *backing = data_.get();
    if (auto *out = dst) {
      for (uint64_t address : addresses) {
        std::memcpy(out, backing + address, Bytes);
        out += Bytes;
      }
    } else {
      // Preserve lane order even for repeated or overlapping addresses.
      const auto *in = src;
      for (uint64_t address : addresses) {
        std::memcpy(backing + address, in, Bytes);
        in += Bytes;
      }
    }
    return true;
  };
  switch (bytes_per_lane) {
  case 1:
    return transfer.template operator()<1>();
  case 2:
    return transfer.template operator()<2>();
  case 4:
    return transfer.template operator()<4>();
  case 8:
    return transfer.template operator()<8>();
  case 16:
    return transfer.template operator()<16>();
  default:
    return false;
  }
}

namespace {

// Dispatch ordinary LDS loads, stores and atomics for uniform and mixed routes.
// Callers prepare buffers and complete retryable global work before entering.
// Check workgroup and backing bounds before narrowing to a physical LDS address.
void execute_lds_access(VectorMemState &d, Wavefront &wf, Lds &lds,
                        const std::array<uint64_t, 64> &addresses, uint64_t lane_mask,
                        const std::vector<uint8_t> &store_data,
                        std::vector<uint8_t> &response_data) {
  const auto window = ds_address_window(d, wf, lds.size_bytes());
  const bool native_ds = d.flat_local_lane_mask == 0 && !d.gds_m0 && !d.gds;
  const uint32_t bytes_per_lane = d.num_elems * d.elem_size;
  uint64_t rejected = lane_mask & d.flat_local_oob_lane_mask;
  // A dense transfer requires complete, materialized lane payloads. Only
  // the fallback needs the target's clipping and violation rules.
  if (native_ds && d.atomic_op == AtomicOp::NONE && !rejected && bytes_per_lane &&
      (lane_mask == UINT32_MAX || lane_mask == UINT64_MAX) && window.end <= UINT32_MAX &&
      lds.try_dense_transfer(wf.cu().host_cpu_flags(),
                             std::span(addresses).first(std::popcount(lane_mask)), bytes_per_lane,
                             window.base, window.end, d.is_load ? response_data.data() : nullptr,
                             d.is_load ? nullptr : store_data.data())) {
    return;
  }

  const auto arch = wf.cu().arch();
  const bool rdna2 = arch == rocjitsu::IsaFamily::Rdna2;
  const bool full_tuple = native_ds && checks_entire_native_ds_address(arch);
  const bool gfx12_native =
      native_ds && (arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5);
  const uint32_t granule = gfx12_native && d.atomic_op == AtomicOp::NONE
                               ? (d.is_load ? std::min(d.elem_size, 4u) : 1u)
                               : d.elem_size;
  const uint64_t reporting_lanes = rdna2 ? (d.gds_m0 ? lane_mask : d.flat_local_lane_mask) : 0;
  const uint32_t minimum = full_tuple || d.atomic_op != AtomicOp::NONE ? bytes_per_lane : granule;
  const bool ordinary = d.atomic_op == AtomicOp::NONE && granule != 0;
  uint64_t lanes = lane_mask & ~rejected;
  while (lanes) {
    const uint32_t lane = std::countr_zero(lanes);
    const uint64_t active = lanes >> lane;
    lanes &= lanes - 1;
    const uint64_t address = addresses[lane];
    if (!window.contains(address, minimum)) {
      rejected |= uint64_t{1} << lane;
      continue;
    }
    if (!ordinary) {
      continue;
    }
    // Partial GFX12 accesses retain complete granules. A full transfer needs no
    // division, and its read overwrites the entire response for this lane.
    uint32_t bytes = bytes_per_lane;
    const uint32_t offset = lane * bytes_per_lane;
    if (native_ds && window.end <= UINT32_MAX) {
      const unsigned count = contiguous_ds_lanes(wf.cu().host_cpu_flags(), addresses.data() + lane,
                                                 active, bytes_per_lane, window.end - address);
      if (count > 1) {
        bytes *= count;
        lanes &= ~((UINT64_MAX >> (64 - count)) << lane);
      }
    }
    if (bytes > window.end - address) {
      bytes = static_cast<uint32_t>(
          whole_element_bytes_in_range(address, bytes_per_lane, granule, window.end));
      d.address_range_violation_lanes |= reporting_lanes & (uint64_t{1} << lane);
      if (d.is_load) {
        std::memset(response_data.data() + offset + bytes, 0, bytes_per_lane - bytes);
      }
    }
    if (d.is_load) {
      std::as_const(lds).read(static_cast<uint32_t>(address), response_data.data() + offset, bytes);
    } else {
      lds.write(static_cast<uint32_t>(address), store_data.data() + offset, bytes);
    }
  }
  lane_mask &= ~rejected;
  d.address_range_violation_lanes |= rejected & reporting_lanes;
  if (d.atomic_op != AtomicOp::NONE) {
    execute_lds_atomic_rmw(d, &lds, addresses, store_data, response_data, lane_mask,
                           d.atomic_op == AtomicOp::BARRIER_ARRIVE &&
                                   wf.cu().observes_lds_barrier_arrival()
                               ? &wf
                               : nullptr);
  } else if (!ordinary) {
    if (d.is_load) {
      lds.vector_load(addresses.data(), lane_mask, d.elem_size, d.num_elems, response_data.data());
    } else {
      lds.vector_store(addresses.data(), lane_mask, d.elem_size, d.num_elems, store_data.data());
    }
  }
  if (d.is_load || d.atomic_op != AtomicOp::NONE) {
    for (uint64_t lanes = rejected; lanes; lanes &= lanes - 1) {
      std::memset(response_data.data() + std::countr_zero(lanes) * bytes_per_lane, 0,
                  bytes_per_lane);
    }
  }
}

bool rejects_atomic_operation(const VectorMemState &d, Wavefront &wf, bool local) {
  if (d.atomic_op == AtomicOp::NONE) {
    return false;
  }
  const bool supported_width = d.elem_size == 4 || d.elem_size == 8;
  // Admission protects each integer evaluator unwrap, including callback-based RMWs.
  if ((supported_width &&
       (scalar_fp_atomic_operation(d.atomic_op).has_value() ||
        (d.elem_size == 8 ? apply_int_atomic<uint64_t>(d.atomic_op, 0, 0).succeeded()
                          : apply_int_atomic<uint32_t>(d.atomic_op, 0, 0).succeeded()))) ||
      (d.elem_size == 4 && is_packed_add(d.atomic_op)) ||
      (local && ((d.elem_size == 4 &&
                  (d.atomic_op == AtomicOp::APPEND || d.atomic_op == AtomicOp::CONSUME)) ||
                 (d.elem_size == 8 && d.atomic_op == AtomicOp::BARRIER_ARRIVE)))) {
    return false;
  }
  wf.report_instruction_execution_error(
      InstructionExecutionError::UnsupportedOperandValue,
      "unsupported atomic operation for this width or memory domain");
  return true;
}

bool rejects_flat_dds(const Instruction &inst, Wavefront &wf, uint64_t request_lanes) {
  if (!(inst.data_as<VectorMemState>()->flat_dds_lane_mask & request_lanes)) {
    return false;
  }
  util::Logger::warn("unsupported FLAT DDS execution: ", inst.mnemonic(),
                     " pc=", std::format("{:#x}", wf.pc), ": CDNA5 DDS backing is not implemented");
  wf.set_unreported_memory_failure("CDNA5 FLAT DDS backing is not implemented");
  return true;
}

} // namespace

void qualify_buffer_residency(VectorMemState &d, const GpuVmAccess &vm) {
  if (d.buffer_residency_checked) {
    return;
  }
  d.buffer_residency_checked = true;
  const auto ranges = vm.nonresident_prt_ranges();
  if (!ranges || ranges->empty()) {
    return;
  }
  auto masks = d.element_lane_masks;
  if (masks.empty()) {
    masks.assign(d.num_elems, d.lane_mask);
  }
  uint64_t missing = 0;
  uint64_t valid = 0;
  for (uint32_t elem = 0; elem < d.num_elems; ++elem) {
    for (uint64_t lanes = masks[elem]; lanes; lanes &= lanes - 1) {
      const unsigned lane = std::countr_zero(lanes);
      const uint64_t bit = uint64_t{1} << lane;
      const uint32_t stride =
          d.scratch_swizzle && (d.scratch_lane_mask & bit) ? d.scratch_addr_stride : 0;
      for (uint32_t offset = 0; offset < d.elem_size;) {
        const auto chunk =
            buffer_element_chunk(d, lane, elem * d.elem_size + offset, d.elem_size - offset, stride,
                                 d.scratch_addr_base_offset);
        if (overlaps_nonresident_prt({chunk.address, chunk.size}, *ranges)) {
          missing |= bit;
          masks[elem] &= ~bit;
          break;
        }
        offset += chunk.size;
      }
    }
    valid |= masks[elem];
  }
  if (missing) {
    d.element_lane_masks = std::move(masks);
    d.lane_mask = valid;
    d.buffer_missing_lanes = missing;
  }
}

VmAccessOutcome GlobalMemPipeline::initiate_access(Instruction &inst, Wavefront &wf) {
  auto &d = *inst.data_as<VectorMemState>();
  if (rejects_atomic_operation(d, wf, false)) {
    return VmAccessOutcome::Malformed;
  }
  d.wg_id = wf.wg_id();
  d.wf_id = wf.wf_id();
  // DDS requires a separate backing implementation. Reject the complete
  // instruction before global or LDS side effects rather than narrowing a
  // DDS address into another workgroup's LDS allocation.
  const uint64_t request_lanes = transpose_request_lane_mask(d, wf.wf_size());
  if (d.ds_memviol) {
    wf.raise_memory_violation("misaligned LDS atomic");
    return VmAccessOutcome::Faulted;
  }
  if (rejects_flat_dds(inst, wf, request_lanes)) {
    return VmAccessOutcome::Faulted;
  }
  if (d.rejects_private_atomic(request_lanes)) {
    const auto arch = wf.cu().arch();
    if (arch != rocjitsu::IsaFamily::Rdna3 && arch != rocjitsu::IsaFamily::Rdna3_5 &&
        arch != rocjitsu::IsaFamily::Rdna4 && arch != rocjitsu::IsaFamily::Cdna5) {
      wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                            "64-bit FLAT atomic addressing private memory");
      return VmAccessOutcome::Malformed;
    }
    // MEMVIOL completes without accessing memory or writing any lane's return tuple.
    d.flat_memory_violation = true;
    return VmAccessOutcome::Complete;
  }
  const uint64_t shared_lanes = d.flat_local_lane_mask & request_lanes;
  const VmAccessOutcome outcome = initiate_global_access(d, wf, request_lanes & ~shared_lanes);
  if (outcome == VmAccessOutcome::Complete && d.has_feedback_result()) {
    if (d.feedback_wait) {
      wf.ensure_memory_wait_scoreboard().complete_deferred_write(*d.feedback_wait,
                                                                 d.feedback_write_lanes(), wf);
      d.feedback_wait.reset();
      if (wf.instruction_execution_failed()) {
        return VmAccessOutcome::Malformed;
      }
    }
    wf.raw_cu().plugin_group().onAmdgpuImageFeedbackQualified(inst, wf);
    if (wf.instruction_execution_failed()) {
      return VmAccessOutcome::Malformed;
    }
  }
  if (outcome != VmAccessOutcome::Complete || shared_lanes == 0) {
    return outcome;
  }

  // Commit LDS only after all retryable global work completes. In particular,
  // a global retry must not repeat an LDS atomic or discard either result set.
  wf.raw_cu().plugin_group().onAmdgpuMixedFlatLdsAccess(inst, wf);
  if (wf.instruction_execution_failed()) {
    return VmAccessOutcome::Malformed;
  }
  execute_lds_access(d, wf, wf.lds(), d.per_lane_addr, shared_lanes, d.store_data, d.response_data);
  return VmAccessOutcome::Complete;
}

VmAccessOutcome qualify_image_feedback(VectorMemState &d, const GpuVmAccess &vm) {
  auto &status = *d.image_status;
  if (status.checked) {
    return VmAccessOutcome::Complete;
  }
  if (!vm.is_current()) {
    return VmAccessOutcome::Revoked;
  }
  if (!vm.info().ready) {
    return VmAccessOutcome::Unavailable;
  }
  const auto ranges = vm.nonresident_prt_ranges();
  if (ranges && !ranges->empty()) {
    const auto qualify = [&](const auto &addresses, uint64_t active) {
      const uint64_t holes = nonresident_texel_lanes(d, addresses, active, ranges.get());
      status.misses |= holes;
      return holes;
    };
    if (!visit_image_sample_taps(d, [&](auto &tap) {
          const uint64_t holes = qualify(tap.addresses, tap.lane_mask);
          if constexpr (requires { tap.missing_lanes; }) {
            tap.missing_lanes |= holes;
          } else {
            tap.translated.nonresident_lanes = image_tap_misses(tap) | holes;
          }
        })) {
      qualify(d.per_lane_addr, d.lane_mask);
    }
  }
  // All other texels retain the ordinary translation, permission and fault behavior.
  status.checked = true;
  return VmAccessOutcome::Complete;
}

VmAccessOutcome GlobalMemPipeline::initiate_global_access(VectorMemState &d, Wavefront &wf,
                                                          uint64_t request_lanes) {
  if (d.image_status && wf.address_space() &&
      (!d.translated.initialized || (d.translated.access && !d.translated.access->info().ready))) {
    d.translated.access = wf.snapshot_vm_access();
    if (!d.translated.access) {
      return VmAccessOutcome::Faulted;
    }
    d.translated.initialized = true;
  }
  if (d.image_status && d.translated.access) {
    const auto outcome = qualify_image_feedback(d, *d.translated.access);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
  }
  if (d.image_status) {
    // Route observers see the nominal footprint. Suppress sparse lanes when issuing the fetch.
    if (!visit_image_sample_taps(d, [](auto &tap) { tap.lane_mask &= ~image_tap_misses(tap); })) {
      d.lane_mask &= ~d.image_status->misses;
    }
    request_lanes &= d.lane_mask;
  }
  if (!d.image_sample) {
    return initiate_texel_access(d, wf, request_lanes);
  }
  auto &sample = *d.image_sample;
  if (request_lanes == 0) {
    sample.next_tap = sample.taps.size();
    return VmAccessOutcome::Complete;
  }
  if (wf.address_space() &&
      (!d.translated.initialized ||
       (sample.next_tap == 0 && d.translated.access && !d.translated.access->info().ready))) {
    d.translated.access = wf.snapshot_vm_access();
    if (!d.translated.access) {
      return VmAccessOutcome::Faulted;
    }
    d.translated.initialized = true;
  }
  if (d.translated.access && !d.translated.access->info().ready) {
    return VmAccessOutcome::Unavailable;
  }
  while (sample.next_tap < sample.taps.size()) {
    auto &tap = sample.taps[sample.next_tap];
    if (!tap.translated.initialized && d.translated.initialized) {
      tap.translated.access = d.translated.access;
      tap.translated.initialized = true;
    }
    // Each tap retains its own request cursor, while all share one VM snapshot.
    // Restore the issue-time parent state before returning, including on retry.
    std::swap(d.per_lane_addr, tap.addresses);
    auto &payload = d.is_load ? d.response_data : d.store_data;
    std::swap(payload, tap.response);
    std::swap(d.translated, tap.translated);
    const auto outcome = initiate_texel_access(d, wf, tap.lane_mask & request_lanes);
    std::swap(d.translated, tap.translated);
    std::swap(payload, tap.response);
    std::swap(d.per_lane_addr, tap.addresses);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    tap.lane_mask &= ~tap.translated.nonresident_lanes.value_or(0);
    ++sample.next_tap;
  }
  return VmAccessOutcome::Complete;
}

VmAccessOutcome GlobalMemPipeline::initiate_texel_access(VectorMemState &d, Wavefront &wf,
                                                         uint64_t request_lanes) {
  if (d.requires_scratch_backing && (d.scratch_lane_mask & request_lanes) &&
      wf.scratch_base() == 0) {
    wf.set_unreported_memory_failure("private access without scratch backing");
    return VmAccessOutcome::Faulted;
  }

  if (d.image_metadata || wf.address_space() || (has_ingress_handler() && wf.process_id() != 0)) {
    const bool has_progress = d.translated.request_index != 0 ||
                              d.translated.completed_bytes != 0 || d.translated.atomic_lane != 0 ||
                              d.translated.atomic_loaded || d.translated.transfer_token.pending();
    const bool may_refresh_unready = d.translated.initialized && d.translated.access &&
                                     !d.translated.access->info().ready && !has_progress;
    if (!d.translated.initialized || may_refresh_unready) {
      d.translated.access = wf.snapshot_vm_access();
      if (!d.translated.access) {
        return VmAccessOutcome::Faulted;
      }
      d.translated.initialized = true;
    }
  }

  if (d.check_texel_residency && d.translated.access) {
    if (!d.translated.access->info().ready) {
      return VmAccessOutcome::Unavailable;
    }
    if (!d.translated.nonresident_lanes) {
      const auto ranges = d.translated.access->nonresident_prt_ranges();
      d.translated.nonresident_lanes =
          nonresident_texel_lanes(d, d.per_lane_addr, request_lanes, ranges.get());
    }
    if (d.texel_status) {
      d.texel_status->failures |= request_lanes & *d.translated.nonresident_lanes;
    }
    request_lanes &= ~*d.translated.nonresident_lanes;
    if (!d.image_sample) {
      d.lane_mask &= ~*d.translated.nonresident_lanes;
    }
  }

  if (d.reports_buffer_residency() && d.translated.access) {
    if (!d.translated.access->info().ready) {
      return VmAccessOutcome::Unavailable;
    }
    qualify_buffer_residency(d, *d.translated.access);
    request_lanes &= d.lane_mask;
  }
  if (d.image_metadata) {
    return initiate_image_metadata_access(d, wf);
  }

  // Swizzle is a per-lane layout property. FLAT can mix private-aperture and
  // global lanes, while a buffer SRD can apply swizzling to every active lane.
  // Issue swizzled and plain groups separately so one group's element stride
  // never leaks into the other. Uniform waves take the single-request path.
  const uint64_t swizzled_lanes = d.scratch_swizzle ? d.scratch_lane_mask & request_lanes : 0;
  const uint64_t plain_lanes = request_lanes & ~swizzled_lanes;
  const uint32_t stride = d.scratch_addr_stride;
  const uint32_t base_offset = d.scratch_addr_base_offset;

  // A KFD binding uses the legacy caches for ordinary local data. Resolve all
  // active requests first so one peer lane cannot enter L1 before another lane
  // reveals a route or a denial. Retain the route decision with this instruction
  // once a deferred request has been prepared.
  const auto try_local_range = [&]() -> std::optional<MemoryIngressAdmission> {
    // Paired nodes and graphics taps have independent addresses outside per_lane_addr.
    if (!local_range_handler_ || !request_lanes || swizzled_lanes || (d.bvh && d.bvh->pair) ||
        d.graphics_sample || d.atomic_op != AtomicOp::NONE || !d.translated.access ||
        !d.translated.access->info().legacy_cache_compatible || d.translated.peer_data_route ||
        !d.translated.requests.empty()) {
      return std::nullopt;
    }
    uint64_t begin = UINT64_MAX, last = 0;
    if (request_lanes == UINT64_MAX || request_lanes == UINT32_MAX) {
      const unsigned lanes = request_lanes == UINT64_MAX ? 64 : 32;
      for (unsigned lane = 0; lane < lanes; ++lane) {
        begin = std::min(begin, d.per_lane_addr[lane]);
        last = std::max(last, d.per_lane_addr[lane]);
      }
    } else {
      for (uint64_t mask = request_lanes; mask; mask &= mask - 1) {
        const uint64_t address = d.per_lane_addr[std::countr_zero(mask)];
        begin = std::min(begin, address);
        last = std::max(last, address);
      }
    }
    const uint64_t bytes = uint64_t{d.elem_size} * d.num_elems;
    // Bound speculation across inactive gaps in a strided wave. The exact-lane
    // path below handles wider requests without probing unrequested pages.
    constexpr uint64_t page = IdentityAddressSpaceTranslator::kPageSize;
    if (bytes && bytes <= UINT64_MAX - last && last + bytes - begin <= 128 * page) {
      return local_range_handler_(
          wf.process_id(), *d.translated.access,
          {begin, last + bytes - begin, d.is_load ? VmAccessKind::Read : VmAccessKind::Write});
    }
    return std::nullopt;
  };
  // Construct the permit in place and hold it through the cache access.
  // Release any declined range before attempting exact ingress.
  auto ingress = try_local_range();
  if (ingress && ingress->outcome != VmAccessOutcome::Complete) {
    ingress.reset();
  }
  if (!ingress && d.translated.access && d.translated.access->info().legacy_cache_compatible &&
      !d.translated.peer_data_route) {
    if (d.translated.access->revoked()) {
      auto refreshed = wf.snapshot_vm_access();
      if (!refreshed || refreshed->revoked()) {
        return VmAccessOutcome::Revoked;
      }
      d.translated.access = std::move(refreshed);
    }
    if (d.atomic_op != AtomicOp::NONE) {
      for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
        if ((request_lanes & (uint64_t{1} << lane)) == 0) {
          continue;
        }
        if (d.translated.access->classify_data_route(d.per_lane_addr[lane], d.elem_size,
                                                     VmAccessKind::Atomic) != VmDataRoute::Local) {
          return d.translated.access->revoked() ? VmAccessOutcome::Revoked
                                                : VmAccessOutcome::Faulted;
        }
      }
    } else if (d.translated.requests.empty()) {
      if (swizzled_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, swizzled_lanes, true,
                                   l1_->transaction_policy(),
                                   /*split_pages=*/true);
      }
      if (request_lanes & ~swizzled_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, request_lanes & ~swizzled_lanes,
                                   false, l1_->transaction_policy(),
                                   /*split_pages=*/true);
      }
      for (auto &request : d.translated.requests) {
        request.route = d.translated.access->classify_data_route(
            request.address, request.size, d.is_load ? VmAccessKind::Read : VmAccessKind::Write);
        if (request.route == VmDataRoute::Faulted) {
          return d.translated.access->revoked() ? VmAccessOutcome::Revoked
                                                : VmAccessOutcome::Faulted;
        }
        if (request.route == VmDataRoute::Deferred) {
          d.translated.peer_data_route = true;
        }
      }
      if (!d.translated.peer_data_route) {
        d.translated.requests.clear();
        d.translated.reordered_data.clear();
      }
    }
  }

  const bool translated_address_space =
      d.translated.access &&
      (!d.translated.access->info().legacy_cache_compatible || d.translated.peer_data_route);

  // With no global requests, there is nothing to admit. Loads still need zero-fill below.
  if (request_lanes && !ingress && !translated_address_space && d.translated.access &&
      has_ingress_handler()) {
    std::vector<MemoryIngressSpan> spans;
    const VmAccessKind access = d.atomic_op != AtomicOp::NONE ? VmAccessKind::Atomic
                                : d.is_load                   ? VmAccessKind::Read
                                                              : VmAccessKind::Write;
    if (d.atomic_op != AtomicOp::NONE) {
      for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
        if ((request_lanes & (uint64_t{1} << lane)) != 0) {
          spans.push_back({d.per_lane_addr[lane], d.elem_size, access});
        }
      }
    } else {
      assert(d.translated.requests.empty());
      if (swizzled_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, swizzled_lanes, true,
                                   l1_->transaction_policy());
      }
      if (request_lanes & ~swizzled_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, request_lanes & ~swizzled_lanes,
                                   false, l1_->transaction_policy());
      }
      spans.reserve(d.translated.requests.size());
      for (const auto &request : d.translated.requests) {
        spans.push_back({request.address, request.size, access});
      }
      d.translated.requests.clear();
      d.translated.reordered_data.clear();
    }
    ingress.emplace(admit_ingress(wf.process_id(), *d.translated.access, spans));
    if (ingress->outcome != VmAccessOutcome::Complete) {
      return ingress->outcome;
    }
  }

  if (d.atomic_op != AtomicOp::NONE) {
    if (translated_address_space) {
      return execute_translated_atomic_rmw(d, request_lanes);
    }
    return execute_atomic_rmw(d, l2_, wf.process_id(), request_lanes,
                              prepared_atomic_boundary_handler_);
  }

  if (translated_address_space) {
    if (d.is_load && d.response_data.empty()) {
      const uint32_t elements = d.graphics_sample ? d.graphics_sample->tap_count : d.num_elems;
      d.response_data.resize(d.wf_size * elements * d.elem_size);
    }
    if (d.translated.requests.empty() && d.translated.request_index == 0) {
      if (swizzled_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, swizzled_lanes, true,
                                   l1_->transaction_policy());
      }
      if (plain_lanes) {
        append_translated_requests(wf.cu().host_cpu_flags(), d, plain_lanes, false,
                                   l1_->transaction_policy());
      }
    }
    return execute_translated_transfer(d, wf.process_id(), peer_cache_read_handler_, l1_,
                                       ingress_handler_);
  }

  if (d.bvh && d.bvh->pair) {
    const unsigned slot_bytes = d.wf_size * 128;
    d.response_data.assign(2 * slot_bytes, 0);
    for (unsigned i = 0; i < 2; ++i) {
      const auto fetch = bvh_node_fetch(d, i, request_lanes);
      if (!fetch.masks[0]) {
        continue;
      }
      const auto outcome =
          l1_->load(fetch.addresses.data(), fetch.masks[0], 64, 2,
                    d.response_data.data() + i * slot_bytes, d.mtype, d.non_temporal,
                    d.request_force_l1_bypass, d.wf_size, wf.process_id(), 0, 0, fetch.masks);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
    return VmAccessOutcome::Complete;
  }

  if (d.graphics_sample) {
    const auto &sample = *d.graphics_sample;
    const uint32_t tap_bytes = d.wf_size * d.elem_size;
    d.response_data.assign(sample.tap_count * tap_bytes, 0);
    for (uint32_t tap = 0; tap < sample.tap_count; ++tap) {
      const auto &request = sample.taps[tap];
      const auto outcome =
          l1_->load(request.addresses.data(), request.lane_mask & request_lanes, d.elem_size, 1,
                    d.response_data.data() + tap * tap_bytes, d.mtype, d.non_temporal,
                    d.request_force_l1_bypass, d.wf_size, wf.process_id());
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
    return VmAccessOutcome::Complete;
  }

  if (d.is_load) {
    d.response_data.assign(d.wf_size * d.num_elems * d.elem_size, 0);
    if (swizzled_lanes) {
      const VmAccessOutcome outcome = l1_->load(
          d.per_lane_addr.data(), swizzled_lanes, d.elem_size, d.num_elems, d.response_data.data(),
          d.mtype, d.non_temporal, d.request_force_l1_bypass, d.wf_size, wf.process_id(), stride,
          base_offset, d.element_lane_masks.view(), d.scratch_swizzle_unit);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
    if (plain_lanes) {
      const VmAccessOutcome outcome = l1_->load(
          d.per_lane_addr.data(), plain_lanes, d.elem_size, d.num_elems, d.response_data.data(),
          d.mtype, d.non_temporal, d.request_force_l1_bypass, d.wf_size, wf.process_id(), 0,
          /*addr_base_offset=*/0, d.element_lane_masks.view());
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
  } else {
    if (swizzled_lanes) {
      const VmAccessOutcome outcome =
          l1_->store(d.per_lane_addr.data(), swizzled_lanes, d.elem_size, d.num_elems,
                     d.store_data.data(), d.mtype, d.non_temporal, d.wf_size, wf.process_id(),
                     stride, base_offset, d.element_lane_masks.view(), d.scratch_swizzle_unit,
                     GpuVmAccessBatchGuard::active() && !wf.raw_cu().debug_active() &&
                         wf.raw_cu().plugin_group().empty());
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
    if (plain_lanes) {
      const VmAccessOutcome outcome =
          l1_->store(d.per_lane_addr.data(), plain_lanes, d.elem_size, d.num_elems,
                     d.store_data.data(), d.mtype, d.non_temporal, d.wf_size, wf.process_id(), 0,
                     /*addr_base_offset=*/0, d.element_lane_masks.view());
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
  }
  return VmAccessOutcome::Complete;
}

MemoryAccessCompletion
GlobalMemPipeline::complete_access(Instruction &inst, Wavefront &wf,
                                   const MemoryAccessCompletionFactory &take_completion) {
  auto &d = *inst.data_as<VectorMemState>();
  if (d.flat_memory_violation && d.rejects_private_atomic(d.lane_mask)) {
    wf.request_unmaskable_memory_trap();
    return MemoryAccessCompletion::Complete;
  }
  if (d.transpose != 0) {
    transpose_response(d);
  }
  return vector_complete(inst, wf, wf.raw_cu(), d.lane_mask, take_completion);
}

bool prepare_ordered_count(Wavefront &wf, VectorMemState &d, uint32_t offset0, uint32_t offset1,
                           uint32_t addr, uint32_t vdst) {
  const bool release = offset1 & 1;
  const bool done = offset1 & 2;
  if ((offset0 & 3) || (done && !release)) {
    wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
    return false;
  }
  // Compute ordered ADD/EXCHANGE use one counter DWORD and the first active
  // source lane. Other shader stages and the multi-counter mode require their
  // own stage and stream-out state.
  const unsigned operation = (offset1 >> 4) & 3;
  if ((offset1 & 0xcc) || operation > 1 || (wf.m0() & 0xf000u)) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue);
    return false;
  }
  d.gds_m0 = wf.m0();
  const uint32_t address = ((wf.m0() >> 16) & ~3u) + offset0;
  d.wf_size = wf.wf_size();
  d.dst_reg_base = wf.vgpr_alloc().base + vdst;
  d.num_elems = 1;
  d.elem_size = 4;
  RegisterAccess regs(wf);
  const auto lanes = ordered_count_lanes(wf, vdst);
  const uint32_t value = lanes.contribution ? regs.read_vgpr(wf.vgpr_alloc().base + addr,
                                                             std::countr_zero(lanes.contribution))
                                            : 0;
  d.ordered_count.emplace(lanes.result, address, value, lanes.contribution && operation == 1,
                          release);
  d.exec_mask = lanes.result ? wf.exec() : 0;
  d.lane_mask = lanes.contribution;
  d.per_lane_addr.fill(address);
  return true;
}

// Only registry-decoded, full-wave loads whose entire result fits private
// registers and already materialized LDS. Leave every other case to the
// regular address preparation, routing and writeback.
bool LocalMemPipeline::try_load_private_lds(const Instruction &inst, Wavefront &wf) {
  auto &cu = wf.raw_cu();
  const auto regs = wf.vgpr_alloc();
  const auto lanes = wf.wf_size();
  const auto mask = vgpr_writeback::prefix(lanes);
  if (!inst.has_builtin_operands(cu.arch()) || tracks_lifecycle() ||
      ScopedOperandDelegate::active() || cu.observes_register_access() ||
      (lanes != 32 && lanes != 64) || wf.exec() != mask || wf.vgpr_write_mask() != mask ||
      wf.gpr_idx_en() || wf.shared_vgprs().count ||
      !cu.owns_vgpr_range(wf, regs.base, regs.count)) {
    return false;
  }

  const auto *info = inst.amdgpu_lds_load();
  const auto *issue = inst.amdgpu_memory_issue_info();
  if (!info || info->parts > info->offsets.size() || !issue ||
      issue->counter_obligations().size() != 1) {
    return false;
  }
  const auto obligation = issue->counter_obligations().front();
  if (obligation.completion_class() != MemoryCompletionClass::LDS ||
      obligation.counter_increment() != 1) {
    return false;
  }
  const auto counter = obligation.wait_counter_type();
  // A plain LDS load names whole VGPRs. Only high-bank selection can
  // change their decoded indices here. Check live ownership in either case.
  const auto &addr = *inst.src_operand(0);
  const auto &result = *inst.dst_operand(0);
  if (addr.delegate() || result.delegate()) {
    return false;
  }
  const RegisterAccess access(wf);
  const bool banked = wf.vgpr_msb_mode() != 0;
  const auto src = banked ? access.source_register(addr) : addr.decoded_vgpr();
  const auto dst =
      banked ? access.memory_destination_register(inst, result) : result.decoded_vgpr();
  if (!src || src->cls != RegClass::VGPR || !dst || dst->cls != RegClass::VGPR ||
      dst->width != info->parts * info->words) {
    return false;
  }
  const auto address = regs.base + src->index;
  const auto destination = regs.base + dst->index;
  if (!regs.contains(address, 1) || !regs.contains(destination, dst->width) ||
      !cu.owns_memory_result_range(wf, destination, dst->width)) {
    return false;
  }
  const auto backing = wf.lds().materialized_prefix();
  const auto range = LdsAllocationRange::from_size(wf.lds_base(), wf.lds_size());
  const auto end = std::min<uint64_t>(range.end, backing.size());
  const auto *source = reinterpret_cast<const uint32_t *>(std::as_const(cu).raw_vgpr_data(address));
  // Capture both sources before a destination can overwrite the address register.
  std::array<std::array<uint64_t, 64>, 2> addresses;
  for (unsigned part = 0; part < info->parts; ++part) {
    const auto offset = info->offsets[part];
    for (unsigned lane = 0; lane < lanes; ++lane) {
      addresses[part][lane] = ds_address(range.begin, source[lane], offset);
    }
    if (!dense_ds_payloads_fit(std::span(addresses[part]).first(lanes),
                               info->words * sizeof(uint32_t), range.begin, end)) {
      return false;
    }
  }

  // Match saturating physical issue and release. The logical register
  // dependency remains pending until its architectural wait.
  const auto complete = [&]<unsigned Words>() {
    wf.wait_counters().increment(counter);
    for (unsigned part = 0; part < info->parts; ++part) {
      load_dense_lds<Words>(cu, destination + part * Words, backing.data(),
                            std::span(addresses[part]).first(lanes));
    }
    wf.release_wait_counter(counter);
    return true;
  };
  switch (info->words) {
  case 1:
    return complete.operator()<1>();
  case 2:
    return complete.operator()<2>();
  case 3:
    return complete.operator()<3>();
  case 4:
    return complete.operator()<4>();
  default:
    return false;
  }
}

void LocalMemPipeline::capture_gds_violations(VectorMemState &data, const Wavefront &wf) {
  assert(data.gds_m0 && wf.cu().arch() == rocjitsu::IsaFamily::Rdna2);
  const auto window = ds_address_window(data, wf, GwsDevice::kGfx10GdsSizeKiB * 1024u);
  const uint64_t bytes = data.elem_size * (data.atomic_op == AtomicOp::NONE ? data.num_elems : 1u);
  const auto capture = [&](const auto &addresses, uint64_t lanes) {
    while (lanes) {
      const auto lane = std::countr_zero(lanes);
      lanes &= lanes - 1;
      if (!window.contains(addresses[lane], bytes)) {
        data.address_range_violation_lanes |= uint64_t{1} << lane;
      }
    }
  };
  const auto requests = transpose_request_lane_mask(data, wf.wf_size());
  capture(data.per_lane_addr, requests);
  if (data.has_second_ds_address(wf.cu().arch(), requests)) {
    capture(data.ds2_per_lane_addr, data.lane_mask);
  }
}

VmAccessOutcome GwsDevice::execute_gds(VectorMemState &d, Wavefront &wf) {
  if (d.lane_mask == 0 || d.num_elems == 0) {
    return VmAccessOutcome::Complete;
  }
  std::lock_guard lock(mutex_);
  auto &share = data_shares_[wf.process_id()];
  if (d.gds_register) {
    const auto &reg = *d.gds_register;
    if (reg.ordered) {
      const uint64_t key = (uint64_t{wf.queue_id()} << 32) | wf.dispatch_id();
      auto &next = share.ordered_walkers[key];
      if (next != reg.logical_wave) {
        return VmAccessOutcome::Unavailable;
      }
      if (reg.flags & 1) {
        next = (next + std::max<unsigned>(1, reg.crawler_increment)) & 0x1fff;
      }
    }
    auto &counter = share.streamout[reg.index];
    const uint64_t old = counter;
    if (reg.ordered && ((reg.flags >> 4) & 3) == 1) {
      counter = reg.operand;
    } else if (reg.subtract) {
      counter -= reg.operand;
    } else {
      counter += reg.operand;
    }
    if (reg.index < 8) {
      counter = static_cast<uint32_t>(counter);
    }
    d.response_data.resize(d.wf_size * d.elem_size);
    std::memcpy(d.response_data.data() + std::countr_zero(d.exec_mask) * d.elem_size, &old,
                d.elem_size);
    return VmAccessOutcome::Complete;
  }
  execute_lds_access(d, wf, share.memory, d.per_lane_addr, d.lane_mask, d.store_data,
                     d.response_data);
  if (d.ds2_active) {
    execute_lds_access(d, wf, share.memory, d.ds2_per_lane_addr, d.lane_mask, d.ds2_store_data,
                       d.ds2_response_data);
  }
  return VmAccessOutcome::Complete;
}

bool native_ds_atomic_misaligned(const VectorMemState &d, rocjitsu::IsaFamily arch,
                                 uint64_t request_lanes) {
  if ((arch != rocjitsu::IsaFamily::Rdna4 && arch != rocjitsu::IsaFamily::Cdna5) ||
      d.flat_local_lane_mask || d.lds_stack_inputs || d.gds || d.atomic_op == AtomicOp::NONE ||
      !d.elem_size) {
    return false;
  }
  for (uint64_t lanes = request_lanes; lanes; lanes &= lanes - 1) {
    const auto lane = std::countr_zero(lanes);
    if ((d.per_lane_addr[lane] % d.elem_size) ||
        (d.ds2_active && (d.ds2_per_lane_addr[lane] % d.elem_size))) {
      return true;
    }
  }
  return false;
}

VmAccessOutcome LocalMemPipeline::initiate_access(Instruction &inst, Wavefront &wf) {
  auto &d = *inst.data_as<VectorMemState>();
  if (rejects_atomic_operation(d, wf, true)) {
    return VmAccessOutcome::Malformed;
  }
  d.wf_size = wf.wf_size();
  if (cdna1_ds_atomic_nullified(d, wf.cu().arch(), wf.vgpr_alloc())) {
    d.exec_mask = d.lane_mask = 0;
    return VmAccessOutcome::Complete;
  }
  const uint64_t request_lanes = transpose_request_lane_mask(d, wf.wf_size());
  // Uniform shared-aperture FLAT must reject unsupported DDS too.
  if (rejects_flat_dds(inst, wf, request_lanes)) {
    return VmAccessOutcome::Faulted;
  }
  d.wg_id = wf.wg_id();
  d.wf_id = wf.wf_id();
  if (d.ordered_count) {
    const auto &op = *d.ordered_count;
    const uint32_t logical_wave = *d.gds_m0 & GwsDevice::kComputeWaveIdMask;
    const auto previous =
        wf.raw_cu().gws_device().ordered_count(wf.process_id(), wf.queue_id(), logical_wave,
                                               op.address, op.value, op.exchange, op.release);
    if (!previous) {
      return VmAccessOutcome::Unavailable;
    }
    d.response_data.resize(d.wf_size * sizeof(uint32_t));
    for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
      std::memcpy(d.response_data.data() + lane * sizeof(uint32_t), &*previous, sizeof(uint32_t));
    }
    return VmAccessOutcome::Complete;
  }
  if (d.ds_memviol) {
    wf.raise_memory_violation("misaligned LDS atomic");
    return VmAccessOutcome::Faulted;
  }
  if (d.lds_stack_inputs) {
    execute_lds_stack(wf, d);
    return VmAccessOutcome::Complete;
  }
  const bool plain_load = d.is_load && d.atomic_op == AtomicOp::NONE;
  if (plain_load) {
    d.response_data.resize(d.wf_size * d.num_elems * d.elem_size);
    if (d.ds2_active) {
      d.ds2_response_data.resize(d.wf_size * d.num_elems * d.elem_size);
    }
  }
  if (d.gds) {
    return wf.raw_cu().gws_device().execute_gds(d, wf);
  }
  const auto arch = wf.cu().arch();
  if (native_ds_atomic_misaligned(d, arch, request_lanes)) {
    wf.raise_memory_violation("misaligned LDS atomic");
    return VmAccessOutcome::Faulted;
  }
  auto access = [&](Lds &backing) {
    execute_lds_access(d, wf, backing, d.per_lane_addr, request_lanes & ~d.ds_oob_lane_mask,
                       d.store_data, d.response_data);
    if (d.ds2_active && request_lanes) {
      if (d.has_second_ds_address(wf.raw_cu().arch(), request_lanes)) {
        execute_lds_access(d, wf, backing, d.ds2_per_lane_addr, d.lane_mask & ~d.ds2_oob_lane_mask,
                           d.ds2_store_data, d.ds2_response_data);
      } else if (d.is_load) {
        d.ds2_response_data = d.response_data;
      }
    }
  };
  if (d.gds_m0) {
    wf.raw_cu().gws_device().access_gds(wf.cu().arch(), wf.process_id(), access);
  } else {
    access(wf.lds());
  }
  if (d.atomic_op != AtomicOp::NONE) {
    return VmAccessOutcome::Complete;
  }

  if (d.is_load) {
    // Per-lane LDS load trace: log addresses and loaded values for first 4 lanes.
    util::Logger::vm([&](auto &os) {
      static thread_local uint64_t ds_ld_trace = 0;
      if (++ds_ld_trace > 80) {
        return;
      }
      os << std::format("{} wg[{}] wf[{}] DS load: esz={} nelm={} ds2={}", wf.cu().full_path(),
                        d.wg_id, d.wf_id, d.elem_size, d.num_elems, d.ds2_active);
      uint32_t stride = d.num_elems * d.elem_size;
      for (uint32_t ln = 0; ln < d.wf_size; ++ln) {
        if (!(d.lane_mask & (1ULL << ln))) {
          continue;
        }
        uint32_t v = 0;
        uint32_t read_size = std::min(stride, 4u);
        if (d.response_data.size() >= ln * stride + read_size) {
          std::memcpy(&v, &d.response_data[ln * stride], read_size);
        }
        os << std::format(" L{}:lds[{:#x}]={:#x}", ln, static_cast<uint32_t>(d.per_lane_addr[ln]),
                          v);
        if (d.ds2_active) {
          uint32_t v2 = 0;
          if (d.ds2_response_data.size() >= ln * stride + read_size) {
            std::memcpy(&v2, &d.ds2_response_data[ln * stride], read_size);
          }
          os << std::format(",lds2[{:#x}]={:#x}", static_cast<uint32_t>(d.ds2_per_lane_addr[ln]),
                            v2);
        }
      }
    });
  } else {
    // Per-lane LDS store trace: log addresses and values for all lanes.
    util::Logger::vm([&](auto &os) {
      static thread_local uint64_t ds_st_trace = 0;
      bool in_region = false;
      for (uint32_t ln = 0; ln < d.wf_size && !in_region; ++ln) {
        if ((d.lane_mask & (1ULL << ln)) && d.per_lane_addr[ln] >= 0x2000 &&
            d.per_lane_addr[ln] < 0x3200) {
          in_region = true;
        }
      }
      if (!in_region && ++ds_st_trace > 80) {
        return;
      }
      os << std::format("{} wg[{}] wf[{}] DS store: esz={} nelm={} ds2={}", wf.cu().full_path(),
                        d.wg_id, d.wf_id, d.elem_size, d.num_elems, d.ds2_active);
      uint32_t stride = d.num_elems * d.elem_size;
      for (uint32_t ln = 0; ln < d.wf_size; ++ln) {
        if (!(d.lane_mask & (1ULL << ln))) {
          continue;
        }
        os << std::format(" L{}:lds[{:#x}]<=", ln, static_cast<uint32_t>(d.per_lane_addr[ln]));
        for (uint32_t e = 0; e < d.num_elems; ++e) {
          uint32_t v = 0;
          uint32_t off = ln * stride + e * d.elem_size;
          uint32_t copy_bytes = std::min(d.elem_size, 4u);
          if (d.store_data.size() >= off + copy_bytes) {
            std::memcpy(&v, &d.store_data[off], copy_bytes);
          }
          os << std::format("{}{:#x}", e ? "," : "", v);
        }
        if (d.ds2_active) {
          uint32_t v2 = 0;
          if (stride >= 4 && d.ds2_store_data.size() >= ln * stride + 4) {
            std::memcpy(&v2, &d.ds2_store_data[ln * stride], 4);
          }
          os << std::format(",lds2[{:#x}]<={:#x}", static_cast<uint32_t>(d.ds2_per_lane_addr[ln]),
                            v2);
        }
      }
    });
  }
  return VmAccessOutcome::Complete;
}

MemoryAccessCompletion
LocalMemPipeline::complete_access(Instruction &inst, Wavefront &wf,
                                  const MemoryAccessCompletionFactory &take_completion) {
  auto &d = *inst.data_as<VectorMemState>();
  if (d.ds2_active && d.is_load) {
    const uint32_t vgpr_count = d.destination_vgpr_count();
    auto &cu = wf.raw_cu();
    if (!cu.owns_vgpr_range(wf, d.dst_reg_base, vgpr_count) ||
        !cu.owns_vgpr_range(wf, d.ds2_dst_reg_base, d.ds2_destination_vgpr_count())) {
      return MemoryAccessCompletion::Complete;
    }
  }
  if (d.transpose != 0) {
    transpose_response(d);
  }
  const uint64_t result_lanes = d.ordered_count ? d.ordered_count->result_lanes : d.lane_mask;
  MemoryAccessCompletion completion =
      vector_complete(inst, wf, wf.raw_cu(), result_lanes, take_completion);

  // DS dual-access: write the second load or returning-atomic result.
  if (d.ds2_active && d.is_load) {
    auto &cu = wf.raw_cu();
    const uint32_t vgpr_count = d.ds2_destination_vgpr_count();
    // Both destination ranges were validated before the first writeback.
    // Two-address loads and returning atomics are b32 or b64, one element per
    // lane, written as plain dwords (the loop below neither extends nor merges
    // d16 halves), which the shared writeback does a wave at a time. LDS stack
    // inputs return one register whatever their element count.
    const bool shared = !d.lds_stack_inputs && d.num_elems == 1 && d.elem_size >= 4 &&
                        vgpr_count == d.elem_size / 4;
    if (!shared || !write_back_response(d, wf, cu, d.ds2_dst_reg_base, vgpr_count,
                                        d.ds2_response_data, d.lane_mask)) {
      for (uint32_t lane = 0; lane < d.wf_size; ++lane) {
        if (!(d.lane_mask & (1ULL << lane))) {
          continue;
        }
        for (uint32_t i = 0; i < vgpr_count; ++i) {
          uint32_t val = 0;
          uint32_t data_offset = lane * d.elem_size + i * 4;
          const uint32_t copy_size = std::min(d.elem_size, 4u);
          // Keep the same fixed-size copy specialization as the first destination.
          if (copy_size == 4) {
            std::memcpy(&val, &d.ds2_response_data[data_offset], 4);
          } else if (copy_size == 2) {
            std::memcpy(&val, &d.ds2_response_data[data_offset], 2);
          } else {
            std::memcpy(&val, &d.ds2_response_data[data_offset], copy_size);
          }
          cu.write_vgpr(d.ds2_dst_reg_base + i, lane, val);
        }
      }
    }
    // Per-lane dual-access completion trace.
    util::Logger::vm([&](auto &os) {
      static thread_local uint64_t ds2_comp_trace = 0;
      if (++ds2_comp_trace > 80) {
        return;
      }
      os << std::format("DS dual-access complete: dst1_v={} dst2_v={}", d.dst_reg_base,
                        d.ds2_dst_reg_base);
      for (uint32_t ln = 0; ln < d.wf_size; ++ln) {
        if (!(d.lane_mask & (1ULL << ln))) {
          continue;
        }
        uint32_t v1 = cu.read_vgpr_storage(d.dst_reg_base, ln);
        uint32_t v2 = cu.read_vgpr_storage(d.ds2_dst_reg_base, ln);
        os << std::format(" L{}:v{}={:#x},v{}={:#x}", ln, d.dst_reg_base, v1, d.ds2_dst_reg_base,
                          v2);
      }
    });
  }
  return completion;
}

void TensorDmaPipeline::record_initial_outcome(Instruction &inst, const Wavefront &wf,
                                               MemoryPipelineStatistics::Terminal terminal) {
  assert(terminal != MemoryPipelineStatistics::Terminal::Cancelled);
  begin_statistics(&inst, wf);
  finish_statistics(&inst, terminal);
}

VmAccessOutcome TensorDmaPipeline::initiate_access(Instruction &inst, Wavefront &wf) {
  return resume_tensor_dma(inst, wf);
}

MemoryAccessCompletion
TensorDmaPipeline::complete_access(Instruction & /*inst*/, Wavefront & /*wf*/,
                                   const MemoryAccessCompletionFactory & /*take_completion*/) {
  return MemoryAccessCompletion::Complete;
}

} // namespace amdgpu
} // namespace rocjitsu
