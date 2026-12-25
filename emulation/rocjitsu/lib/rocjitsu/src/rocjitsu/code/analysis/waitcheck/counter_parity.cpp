// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/analyzer.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/valu_operand_bytes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace rocjitsu::waitcheck_detail {

void Analyzer::apply_counter_parity_wait(PendingState &state, WaitCounterKind counter,
                                         uint32_t count, rocjitsu::IsaFamily arch) {
  switch (counter) {
  case WaitCounterKind::Load:
  case WaitCounterKind::Store:
  case WaitCounterKind::Ds:
  case WaitCounterKind::Sample:
  case WaitCounterKind::Bvh:
  case WaitCounterKind::Async:
    (void)apply_memory_wait(state, counter, count, arch);
    break;
  case WaitCounterKind::Km:
    (void)apply_kmcnt_wait(state, count, arch);
    break;
  case WaitCounterKind::X:
    apply_xcnt_wait(state, count);
    break;
  case WaitCounterKind::Exp:
  case WaitCounterKind::Tensor:
  case WaitCounterKind::VmVsrc:
  case WaitCounterKind::VaVdst:
    (void)apply_counter_wait(state, counter, count, arch);
    break;
  case WaitCounterKind::Depctr:
  case WaitCounterKind::Count:
    break;
  }
}

// Preserve encoded joint waits when comparing a field against its omission.
// Replaying the individual counters loses FLAT completion and its X prefix.
void Analyzer::apply_joint_parity_waits(PendingState &state, const PendingWaitGroup &group,
                                        WaitCounterKind audited, bool include_audited,
                                        rocjitsu::IsaFamily arch) {
  for (auto fields : group.joint_flat_waits) {
    if (!include_audited) {
      fields[counter_index(audited)].reset();
    }
    (void)apply_wait_fields(state, fields, arch);
  }
}

bool Analyzer::is_vm_vsrc_primary_counter(WaitCounterKind counter) {
  return counter == WaitCounterKind::Load || counter == WaitCounterKind::Store ||
         counter == WaitCounterKind::Ds || counter == WaitCounterKind::Sample ||
         counter == WaitCounterKind::Bvh;
}

void Analyzer::record_vm_vsrc_parity_companions(PendingWaitGroup &group, const WaitFields &fields,
                                                rocjitsu::IsaFamily arch) {
  if (!amdgpu::supports_expert_scheduling(arch) ||
      group.state_before.pending[counter_index(WaitCounterKind::VmVsrc)].empty()) {
    return;
  }
  WaitFields primary{};
  for (size_t i = 0; i < fields.size(); ++i) {
    if (is_vm_vsrc_primary_counter(static_cast<WaitCounterKind>(i))) {
      primary[i] = fields[i];
    }
  }
  if (std::ranges::any_of(primary, [](auto count) { return count.has_value(); })) {
    group.vm_vsrc_companions.push_back(primary);
  }
}

bool Analyzer::has_counter_parity_candidate(const PendingState &state, WaitCounterKind counter) {
  if (counter == WaitCounterKind::VaVdst) {
    return !state.pending[counter_index(counter)].empty() || !state.va_vdst_hazards.hazards.empty();
  }
  if (counter == WaitCounterKind::Depctr || counter == WaitCounterKind::Count) {
    return false;
  }
  if (!state.pending[counter_index(counter)].empty()) {
    return true;
  }

  // Split memory-counter waits may also retire an older VM_VSRC event, and
  // LOADCNT/KMCNT may imply an X_CNT wait. A future dependency can justify
  // the current wait only when one of those events already existed before
  // the wait. Events issued after it cannot retroactively make it useful.
  for (auto companion : {WaitCounterKind::VmVsrc, WaitCounterKind::X}) {
    if (counter_may_retire_event(counter, companion) &&
        !state.pending[counter_index(companion)].empty()) {
      return true;
    }
  }
  return false;
}

bool Analyzer::counter_may_retire_event(WaitCounterKind emitted_counter,
                                        WaitCounterKind pending_counter) {
  if (pending_counter == emitted_counter) {
    return true;
  }
  if (pending_counter == WaitCounterKind::VmVsrc) {
    return is_vm_vsrc_primary_counter(emitted_counter);
  }
  return pending_counter == WaitCounterKind::X &&
         (is_vm_vsrc_primary_counter(emitted_counter) || emitted_counter == WaitCounterKind::Km ||
          emitted_counter == WaitCounterKind::Async);
}

std::optional<uint32_t> Analyzer::implied_counter_requirement(const PendingState &state,
                                                              const PendingEvent &event,
                                                              WaitCounterKind emitted_counter,
                                                              rocjitsu::IsaFamily arch) {
  const auto no_wait = counter_no_wait_value(arch, emitted_counter).value();
  if (!no_wait || event.counter == emitted_counter ||
      !counter_may_retire_event(emitted_counter, event.counter)) {
    return std::nullopt;
  }

  auto is_sufficient = [&](uint32_t count) {
    PendingState after = state;
    apply_counter_parity_wait(after, emitted_counter, count, arch);
    const auto &pending = after.pending[counter_index(event.counter)];
    return !std::ranges::any_of(pending, [&](const PendingEvent &candidate) {
      return same_event_identity(candidate, event);
    });
  };
  if (!is_sufficient(0)) {
    return std::nullopt;
  }

  // Sufficiency is monotonic: a lower counter is always at least as strong.
  // Find the weakest sufficient value without copying a potentially large
  // pending state once for every representable counter value.
  uint32_t lower = 0;
  uint32_t upper = *no_wait;
  while (lower + 1 < upper) {
    const uint32_t middle = lower + (upper - lower) / 2;
    if (is_sufficient(middle)) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return lower;
}

void Analyzer::record_counter_underaccounting(WaitcheckCounterUnderaccountingDiagnostic diag) {
  if (current_kernel_ && !diag.has_kernel) {
    diag.has_kernel = true;
    diag.kernel_name = current_kernel_->name;
    diag.kernel_entry_offset = current_kernel_->entry_offset;
  }
  const auto key =
      std::make_tuple(diag.kernel_name, diag.counter, diag.wait_section_offset,
                      diag.consumer_section_offset, diag.producer_section_offset,
                      diag.emitted_count, diag.required_count, diag.has_required_dependency);
  if (!counter_underaccounting_keys_.insert(key).second) {
    return;
  }

  ++report_.counter_underaccounting_observed;
  if (!diag.has_required_dependency) {
    ++report_.counter_unmodeled_wait_observed;
  }
  if (report_.counter_underaccounting_diagnostics.size() <
      options_.max_counter_parity_diagnostics) {
    report_.counter_underaccounting_diagnostics.push_back(std::move(diag));
  } else {
    report_.counter_parity_diagnostics_truncated = true;
  }
}

unsigned Analyzer::gfx12_memory_scope(const Instruction &instruction) {
  // VGLOBAL and VFLAT encode SCOPE in the same position on RDNA4 and CDNA5.
  const auto opcode = instruction.mnemonic();
  if ((!opcode.starts_with("global_") && !opcode.starts_with("flat_")) ||
      !instruction.raw_encoding() || instruction.size() != sizeof(cdna5::VglobalMachineInst)) {
    return 0;
  }
  cdna5::VglobalMachineInst encoding{};
  std::memcpy(&encoding, instruction.raw_encoding(), sizeof(encoding));
  return encoding.scope;
}

bool Analyzer::gfx12_cache_wait_matches(const PendingWaitGroup &group, const Instruction &consumer,
                                        WaitCounterKind counter, rocjitsu::IsaFamily arch) const {
  const bool cdna5 = arch == rocjitsu::IsaFamily::Cdna5;
  if ((!cdna5 && arch != rocjitsu::IsaFamily::Rdna4) ||
      (counter != WaitCounterKind::Load && counter != WaitCounterKind::Store) ||
      !consumer.parent()) {
    return false;
  }
  const auto idx = counter_index(counter);
  const auto &ages = group.state_before.pending_event_ages[idx].values;
  const bool pending_wb =
      counter == WaitCounterKind::Store && ages[static_cast<size_t>(WaitEventKind::GlobalWb)] == 0;
  if ((!cdna5 && !pending_wb) ||
      std::ranges::all_of(ages, [](uint8_t age) { return age == kNoPendingEventAge; })) {
    return false;
  }

  // Cache scope and the affected operation both matter. The compact queue
  // state alone cannot distinguish a scratch store from a global store,
  // or a returning atomic from an ordinary read on LOADCNT.
  const auto &instructions = consumer.parent()->instructions();
  auto it = decltype(instructions.begin())(&consumer);
  const auto end = instructions.end();
  auto transparent = [](const Instruction &inst) {
    if (!(inst.flags() & (VALU | SALU)) ||
        (inst.flags() &
         (MEMORY_OP | MEMORY_WAIT_PRODUCER | EMBEDDED_MEMORY_WAIT | BARRIER | BRANCH | COND_BRANCH |
          INDIRECT_CALL | INDIRECT_BRANCH | PROGRAM_TERMINATOR | WAITCNT))) {
      return false;
    }
    const auto op = inst.mnemonic();
    return !op.starts_with("s_setreg") && !op.starts_with("s_sendmsg") &&
           !op.starts_with("s_trap") && !op.starts_with("s_wait");
  };

  unsigned steps = 0;
  for (; it != end && steps < 32; ++it, ++steps) {
    if ((*it).flags() & WAITCNT) {
      const auto fields = explicit_wait_fields(*it, arch).value();
      if (fields && !(*fields)[idx]) {
        continue; // An independent wait cannot retire this cache operation.
      }
    }
    if (!transparent(*it)) {
      break;
    }
  }
  if (it == end) {
    return false;
  }
  const auto next = (*it).mnemonic();
  const bool writeback = cdna5 && next == "global_wb" && gfx12_memory_scope(*it) >= 2;
  const bool follow_load = cdna5 && counter == WaitCounterKind::Load &&
                           (next.starts_with("global_load_") || next.starts_with("buffer_load_") ||
                            next.starts_with("tbuffer_load_"));
  // Release sequences wait for GLOBAL_WB's acknowledgment before a store,
  // atomic or acquire invalidate at the same scope. GFX120x needs writeback
  // only at system scope. GFX125x also uses it at device scope.
  const unsigned scope = pending_wb ? gfx12_memory_scope(*it) : 0;
  const bool wb_ack = scope >= (cdna5 ? 2u : 3u) &&
                      (next == "global_inv" || next.starts_with("global_store_") ||
                       next.starts_with("global_atomic_") || next.starts_with("flat_store_") ||
                       next.starts_with("flat_atomic_"));
  if (!writeback && !follow_load && !wb_ack) {
    return false;
  }

  // Work backwards within this basic block, across scalar/vector arithmetic
  // and the wait group itself. A prior wait on this field, branch, or memory
  // operation for which we have no ordering proof ends the search.
  it = decltype(instructions.begin())(&consumer);
  for (unsigned step = 0; step < 64 && it != instructions.begin(); ++step) {
    const Instruction &previous = *--it;
    if (previous.src_loc() >= group.section_offset) {
      // An embedded wait can share the consumer, but memory between a wait
      // group and its first consumer is never part of that wait group.
      if (!(previous.flags() & WAITCNT)) {
        return false;
      }
      continue;
    }
    if (transparent(previous)) {
      continue;
    }
    if (previous.flags() & WAITCNT) {
      const auto fields = explicit_wait_fields(previous, arch).value();
      if (!fields || (*fields)[idx]) {
        return false;
      }
      continue;
    }
    const auto op = previous.mnemonic();
    if (wb_ack) {
      return op == "global_wb" && gfx12_memory_scope(previous) == scope;
    }
    if (follow_load) {
      return op == "global_inv" && gfx12_memory_scope(previous) >= 2;
    }
    if (!(op.starts_with("global_") || op.starts_with("buffer_") || op.starts_with("tbuffer_"))) {
      return false;
    }
    if (!is_vmem_store(previous) && !is_vmem_atomic(previous)) {
      return false;
    }
    // Global reads never dirty L2. Only writes and read-modify-writes
    // have data that a release writeback needs to publish.
    const auto events = effective_events(previous, {.known = false}, arch);
    return std::ranges::any_of(
        events, [counter](const ClassifiedEvent &event) { return event.counter == counter; });
  }
  return false;
}

bool Analyzer::legacy_buffer_wbl2_wait_matches(const PendingWaitGroup &group,
                                               WaitCounterKind counter, rocjitsu::IsaFamily arch) {
  if ((arch != rocjitsu::IsaFamily::Cdna2 && arch != rocjitsu::IsaFamily::Cdna3 &&
       arch != rocjitsu::IsaFamily::Cdna4) ||
      counter != WaitCounterKind::Load) {
    return false;
  }
  // BUFFER_WBL2 raises legacy VM_CNT and its ACK must complete before a
  // release can proceed. A register dependency on an older load may need
  // only vmcnt(1), but cannot justify weakening this vmcnt(0).
  return std::ranges::any_of(group.state_before.pending[counter_index(counter)],
                             [&](const PendingEvent &event) {
                               return event.kind == WaitEventKind::GlobalWb &&
                                      event.instruction.str().starts_with("buffer_wbl2") &&
                                      event_can_reach_wait(event, group.section_offset, arch);
                             });
}

// LLVM drains a returning atomic or an atomic load before invalidating
// L1 and then L0 for an agent- or system-scope acquire. Require both
// invalidations and the directly preceding issue and wait in one block.
const Instruction *Analyzer::legacy_rdna_acquire_issue(const PendingWaitGroup &group,
                                                       const Instruction &consumer,
                                                       rocjitsu::IsaFamily arch) const {
  if (consumer.mnemonic() != "buffer_gl1_inv" || !consumer.parent() || !current_kernel_ ||
      group.state_before.exec_empty || group.state_before.expert_exec_empty ||
      group.emitted_counts[counter_index(WaitCounterKind::Load)] != 0 ||
      group.section_offset != group.last_wait_section_offset) {
    return nullptr;
  }
  const auto &instructions = consumer.parent()->instructions();
  auto it = decltype(instructions.begin())(&consumer);
  auto next = it;
  if (++next == instructions.end() || (*next).mnemonic() != "buffer_gl0_inv" ||
      it == instructions.begin()) {
    return nullptr;
  }
  const auto &wait = *--it;
  if (wait.mnemonic() != "s_waitcnt" || wait.src_loc() != group.section_offset ||
      it == instructions.begin()) {
    return nullptr;
  }
  const auto &issue = *--it;
  const bool atomic = issue.mnemonic().starts_with("global_atomic_");
  if ((!atomic && !issue.mnemonic().starts_with("global_load_")) || !issue.raw_encoding()) {
    return nullptr;
  }
  // A returning atomic can also have a memory destination.
  bool allocated_result = false;
  for (int i = 0; i < issue.num_dst_operands(); ++i) {
    if (const auto reg = issue.dst_operand(i)->decoded_vgpr()) {
      if (reg->index + reg->width > current_kernel_->min_vgprs) {
        return nullptr;
      }
      allocated_result = true;
    }
  }
  if (!allocated_result) {
    return nullptr;
  }
  // For loads GFX10 bypasses both caches with GLC + DLC. GFX11 uses
  // GLC alone. On atomics GLC requests the result on the load counter.
  if (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) {
    rdna1::FlatMachineInst op{};
    if (issue.size() != sizeof(op)) {
      return nullptr;
    }
    std::memcpy(&op, issue.raw_encoding(), sizeof(op));
    return op.glc && (atomic || op.dlc) && !op.lds ? &issue : nullptr;
  }
  if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
    rdna3::FlatGlobalMachineInst op{};
    if (issue.size() != sizeof(op)) {
      return nullptr;
    }
    std::memcpy(&op, issue.raw_encoding(), sizeof(op));
    return op.glc ? &issue : nullptr;
  }
  return nullptr;
}

bool Analyzer::is_constant_vgpr_overwrite(const Instruction &inst, RegisterRef reg) {
  if (reg.cls != RegClass::VGPR || inst.mnemonic() != "v_mov_b32_e32") {
    return false;
  }
  const auto *source = inst.src_operand(0);
  return source && source->const_value().has_value();
}

bool Analyzer::needs_constant_overwrite_parity_path(const CounterParityRequirement &candidate,
                                                    const Instruction &immediate_consumer,
                                                    WaitCounterKind counter, uint32_t emitted_count,
                                                    rocjitsu::IsaFamily arch) const {
  return candidate.required_count == emitted_count && candidate.event.counter == counter &&
         !candidate.event.present_on_all_paths && candidate.consumer == &immediate_consumer &&
         candidate.access == WaitcheckAccessKind::Def &&
         is_constant_vgpr_overwrite(immediate_consumer, candidate.reg) &&
         access_requires_active_lane(immediate_consumer, candidate.reg) &&
         !guarded_lane_operand(candidate.event, immediate_consumer, candidate.reg, candidate.access,
                               arch) &&
         !has_guarded_scratch_result(candidate.event);
}

void Analyzer::collect_counter_parity_requirements(
    const PendingWaitGroup &group, const Instruction &consumer, const WaitDefUse &du,
    uint64_t consumer_section_offset, uint64_t consumer_file_offset, rocjitsu::IsaFamily arch,
    std::array<std::optional<CounterParityRequirement>, kCounterCount> &requirements,
    std::optional<WaitCounterKind> drained, bool forward_search,
    CounterParityAlternatives *alternatives, const GprIndexState &lookahead_index) {
  const PendingState *requirement_state = &group.state_before;
  const auto &gpr_index = forward_search ? lookahead_index : requirement_state->gpr_index;
  const auto current_events = issued_events(consumer, *requirement_state, arch);
  const bool prefetch = arch == rocjitsu::IsaFamily::Cdna5 && is_scalar_prefetch(consumer);
  if (prefetch && requirement_state->prefetch_enabled == false) {
    return;
  }
  std::optional<PendingState> xcnt_adjusted_state;
  if (!prefetch && std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
        return event.counter == WaitCounterKind::X;
      })) {
    xcnt_adjusted_state.emplace(group.state_before);
    apply_implicit_xcnt_ordering(*xcnt_adjusted_state, consumer, du, current_events, arch);
    requirement_state = &*xcnt_adjusted_state;
  }
  std::optional<PendingState> x_without_field;
  if (arch == rocjitsu::IsaFamily::Cdna5 &&
      group.emitted_counts[counter_index(WaitCounterKind::X)] &&
      !requirement_state->pending[counter_index(WaitCounterKind::X)].empty()) {
    for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
      if (i == counter_index(WaitCounterKind::X) || !group.emitted_counts[i]) {
        continue;
      }
      if (!x_without_field) {
        x_without_field = *requirement_state;
        apply_joint_parity_waits(*x_without_field, group, WaitCounterKind::X, false, arch);
      }
      apply_counter_parity_wait(*x_without_field, static_cast<WaitCounterKind>(i),
                                *group.emitted_counts[i], arch);
    }
  }
  // If the companion waits leave any prefetch translation live, X must
  // still protect it. Keep that encoded X count when deciding whether
  // a companion is independently needed for the other translations.
  const bool prefetch_needs_x =
      prefetch && x_without_field &&
      std::ranges::any_of(x_without_field->pending[counter_index(WaitCounterKind::X)],
                          [&](const PendingEvent &event) {
                            return event_can_reach_wait(event, group.section_offset, arch);
                          });
  auto record_dependency = [&](const PendingEvent &event, RegisterRef reg,
                               WaitcheckAccessKind access, uint32_t required_count) {
    // A branch, bank update, or other implicit X wait retires replay
    // sources before this instruction observes or changes registers.
    if (drained == event.counter ||
        (event.counter == WaitCounterKind::X && arch == rocjitsu::IsaFamily::Cdna5 &&
         is_xcnt_drain(consumer))) {
      return;
    }
    bool can_improve = CounterParityRequirement::can_improve(
        requirements[counter_index(event.counter)], required_count);
    const auto can_retain_equal = [&](WaitCounterKind counter, uint32_t count) {
      const auto index = counter_index(counter);
      const auto &current = requirements[index];
      return alternatives && counter == event.counter && group.emitted_counts[index] && current &&
             current->required_count == count &&
             needs_constant_overwrite_parity_path(*current, consumer, counter,
                                                  *group.emitted_counts[index], arch);
    };
    can_improve |= can_retain_equal(event.counter, required_count);
    // No other field can retire a VA_VDST event. If this count cannot
    // improve its own field, skip the reachability replay. Preserve the first
    // cached proof when contexts or WMMA operands can differ at one offset.
    if (!can_improve && event.counter == WaitCounterKind::VaVdst &&
        !has_shared_cfg_contexts(group.section_offset)) {
      if (!event.wmma_wait_states) {
        return;
      }
      // A wait group's snapshot belongs to one section. All events at a
      // producer offset are adjacent, including those from different banks.
      const auto &queue = group.state_before.pending[counter_index(event.counter)];
      const auto peers =
          std::ranges::equal_range(queue, event.section_offset, {}, &PendingEvent::section_offset);
      if (std::ranges::all_of(peers, [&](const PendingEvent &peer) {
            return peer.wmma_operands == event.wmma_operands;
          })) {
        return;
      }
    }
    for (size_t counter_idx = 0; !can_improve && counter_idx < group.emitted_counts.size();
         ++counter_idx) {
      if (!group.emitted_counts[counter_idx]) {
        continue;
      }
      const auto emitted_counter = static_cast<WaitCounterKind>(counter_idx);
      const auto &current = requirements[counter_idx];
      can_improve = counter_may_retire_event(emitted_counter, event.counter) &&
                    (!current || current->required_count != 0);
    }
    if (!can_improve) {
      return;
    }
    if (!event_can_reach_wait(event, group.section_offset, arch)) {
      return;
    }
    auto record_requirement = [&](WaitCounterKind counter, uint32_t count) {
      const auto index = counter_index(counter);
      auto &strongest = requirements[index];
      if (!CounterParityRequirement::can_improve(strongest, count) &&
          can_retain_equal(counter, count)) {
        auto &pool = alternatives->values[index];
        if (pool.size() < kMaxParityAlternatives) {
          pool.push_back(CounterParityRequirement{event, reg, access, count, &consumer,
                                                  consumer_section_offset, consumer_file_offset});
        }
        return;
      }
      if (CounterParityRequirement::can_improve(strongest, count)) {
        CounterParityRequirement candidate{
            event, reg, access, count, &consumer, consumer_section_offset, consumer_file_offset};
        if (counter == event.counter) {
          if (counter == WaitCounterKind::VmVsrc && group.vm_vsrc_without_field) {
            const auto &sources = group.vm_vsrc_without_field->pending[counter_index(counter)];
            if (find_event(sources, event) == sources.end()) {
              return;
            }
          }
          const auto witness = cross_lane_parity_witness(group, candidate, arch);
          if (witness == false) {
            return;
          }
          candidate.witness_unknown =
              !witness.has_value() || uncertain_indexed_access(consumer, reg, access, gpr_index);
          if (!refine_guarded_load_count(group, arch, candidate)) {
            return;
          }
        }
        if (CounterParityRequirement::can_improve(strongest, candidate.required_count)) {
          strongest = std::move(candidate);
          if (alternatives) {
            alternatives->values[index].clear();
          }
        }
      }
    };
    const bool translation_order = access == WaitcheckAccessKind::MemoryOrder &&
                                   event.counter == WaitCounterKind::X &&
                                   (prefetch || is_vmem_atomic(consumer));
    const bool direct =
        event.counter != WaitCounterKind::X || !x_without_field ||
        std::ranges::any_of(
            x_without_field->pending[counter_index(WaitCounterKind::X)],
            [&](const PendingEvent &remaining) { return same_event_identity(remaining, event); });
    if (direct) {
      record_requirement(event.counter, required_count);
    }
    if (translation_order && (prefetch_needs_x || !prefetch) &&
        group.emitted_counts[counter_index(WaitCounterKind::X)].value_or(UINT32_MAX) <=
            required_count) {
      return;
    }

    // A split GFX12 memory-counter wait may also retire the
    // corresponding VM_VSRC or X_CNT event. Attribute that
    // dependency to the emitted field so a compiler using
    // the implied form compares against its effective
    // semantic strength rather than looking redundant.
    for (size_t counter_idx = 0; counter_idx < group.emitted_counts.size(); ++counter_idx) {
      if (!group.emitted_counts[counter_idx]) {
        continue;
      }
      const auto emitted_counter = static_cast<WaitCounterKind>(counter_idx);
      if (const auto implied =
              implied_counter_requirement(*requirement_state, event, emitted_counter, arch)) {
        record_requirement(emitted_counter, *implied);
      }
    }
  };
  if (prefetch && drained != WaitCounterKind::X && !forward_search) {
    for (const auto &event : requirement_state->pending[counter_index(WaitCounterKind::X)]) {
      record_dependency(event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder,
                        dependency_required_count(*requirement_state, event, arch).value());
    }
  }
  visit_dependencies(*requirement_state, consumer, du, current_events, arch, record_dependency);

  // Later TRANS uses require the staged search, which advances the issue
  // windows and EXEC together. A fixed snapshot is only valid at this use.
  if (!forward_search && group.emitted_counts[counter_index(WaitCounterKind::VaVdst)]) {
    auto &requirement = requirements[counter_index(WaitCounterKind::VaVdst)];
    if (CounterParityRequirement::can_improve(requirement, 0)) {
      if (auto trans =
              trans_result_requirement(*requirement_state, consumer, du, arch,
                                       consumer_section_offset, consumer_file_offset, &group)) {
        requirement = std::move(trans);
      }
    }
  }

  if (expert_waits_enabled(*requirement_state) && dsdir_wait_va_vdst(consumer)) {
    auto &strongest = requirements[counter_index(WaitCounterKind::VaVdst)];
    du.defs.for_each([&](RegisterRef ref) {
      if (ref.cls != RegClass::VGPR || ref.index >= REGISTER_SET_MAX_VGPRS) {
        return;
      }
      const auto [hazard, required_count] =
          requirement_state->va_vdst_hazards.requirement(ref.index);
      if (!hazard || (strongest && strongest->required_count <= required_count)) {
        return;
      }

      PendingEvent producer;
      producer.counter = WaitCounterKind::VaVdst;
      producer.section_name = hazard->producer.section_name;
      producer.section_offset = hazard->producer.section_offset;
      producer.file_offset = hazard->producer.file_offset;
      producer.instruction = hazard->producer.instruction;
      strongest = CounterParityRequirement{std::move(producer), ref,       WaitcheckAccessKind::Def,
                                           required_count,      &consumer, consumer_section_offset,
                                           consumer_file_offset};
    });
  }

  if (amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
      consumer.mnemonic() == "s_barrier") {
    // LLVM synchronization lowering may attach a local-memory ordering
    // requirement to a barrier even when the final instruction has no
    // explicit register operands. Attribute a legacy LGKM drain to the
    // strongest outstanding LGKM event instead of losing that final-ISA
    // intent as an unmodeled wait.
    auto &strongest = requirements[counter_index(WaitCounterKind::Ds)];
    for (const PendingEvent &event :
         requirement_state->pending[counter_index(WaitCounterKind::Ds)]) {
      if (!event_can_reach_wait(event, group.section_offset, arch)) {
        continue;
      }
      const uint32_t required_count =
          dependency_required_count(*requirement_state, event, arch).value();
      if (!strongest || required_count < strongest->required_count) {
        strongest = CounterParityRequirement{event,
                                             RegisterRef{RegClass::PC, 0, 1},
                                             WaitcheckAccessKind::MemoryOrder,
                                             required_count,
                                             &consumer,
                                             consumer_section_offset,
                                             consumer_file_offset};
      }
    }
  }

  if (!amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
      consumer.mnemonic().starts_with("s_barrier_signal")) {
    // Split barriers do not encode an implicit DS drain. LLVM-produced
    // synchronization sequences therefore place s_wait_dscnt 0 before the
    // signal when LDS operations are outstanding. Attribute that field to
    // the barrier's memory-order requirement; otherwise forward lookahead
    // can incorrectly attach the deliberately strong wait to a register
    // dependency after the matching barrier wait.
    auto &strongest = requirements[counter_index(WaitCounterKind::Ds)];
    for (const PendingEvent &event :
         requirement_state->pending[counter_index(WaitCounterKind::Ds)]) {
      if (!event_can_reach_wait(event, group.section_offset, arch)) {
        continue;
      }
      strongest = CounterParityRequirement{event,
                                           RegisterRef{RegClass::PC, 0, 1},
                                           WaitcheckAccessKind::MemoryOrder,
                                           0,
                                           &consumer,
                                           consumer_section_offset,
                                           consumer_file_offset};
      break;
    }
  }

  const auto *legacy_issue = legacy_rdna_acquire_issue(group, consumer, arch);
  if (legacy_issue || (!amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
                       consumer.mnemonic() == "global_inv")) {
    // GLOBAL_INV can order several address spaces. In the legacy sequence
    // only the VM zero for the adjacent global result has a known purpose.
    constexpr std::array fence_counters{WaitCounterKind::Load, WaitCounterKind::Store,
                                        WaitCounterKind::Ds, WaitCounterKind::Sample,
                                        WaitCounterKind::Bvh};
    for (WaitCounterKind counter : fence_counters) {
      const size_t counter_idx = counter_index(counter);
      if (!group.emitted_counts[counter_idx] ||
          (legacy_issue && counter != WaitCounterKind::Load)) {
        continue;
      }
      auto &strongest = requirements[counter_idx];
      for (const PendingEvent &event : requirement_state->pending[counter_idx]) {
        if ((legacy_issue && (event.section_offset != legacy_issue->src_loc() ||
                              event.kind != WaitEventKind::VmemNoSamplerLoad)) ||
            !event_can_reach_wait(event, group.section_offset, arch)) {
          continue;
        }
        strongest = CounterParityRequirement{event,
                                             RegisterRef{RegClass::PC, 0, 1},
                                             WaitcheckAccessKind::MemoryOrder,
                                             0,
                                             &consumer,
                                             consumer_section_offset,
                                             consumer_file_offset};
        break;
      }
    }
  }

  if (consumer.mnemonic() == "s_barrier" || consumer.mnemonic().starts_with("ds_")) {
    for (size_t counter_idx = 0; counter_idx < requirement_state->pending.size(); ++counter_idx) {
      auto &strongest = requirements[counter_idx];
      for (const PendingEvent &event : requirement_state->pending[counter_idx]) {
        if (!event.check_counter_parity_order ||
            !event_can_reach_wait(event, group.section_offset, arch)) {
          continue;
        }
        const uint32_t required_count =
            dependency_required_count(*requirement_state, event, arch).value();
        if (!strongest || required_count < strongest->required_count) {
          strongest = CounterParityRequirement{event,
                                               RegisterRef{RegClass::PC, 0, 1},
                                               WaitcheckAccessKind::MemoryOrder,
                                               required_count,
                                               &consumer,
                                               consumer_section_offset,
                                               consumer_file_offset};
        }
      }
    }
  }
}

std::optional<CounterParityRequirement> Analyzer::find_forward_counter_parity_requirement(
    const PendingWaitGroup &group, const Instruction &first_consumer,
    uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
    rocjitsu::IsaFamily arch, bool function_boundary, bool &complete, bool &reached_partial_wait,
    bool &reached_expert_completion) {
  if (!current_cfg_view_index_ || *current_cfg_view_index_ >= cfg_views_.size()) {
    return std::nullopt;
  }

  const CfgBlockView &start_block = cfg_views_[*current_cfg_view_index_];
  const auto start_it = std::ranges::find_if(start_block.instructions, [&](const auto &view) {
    return view.instruction == &first_consumer &&
           view.section_offset == first_consumer_section_offset;
  });
  if (start_it == start_block.instructions.end()) {
    return std::nullopt;
  }

  RegisterSet possible_uses;
  RegisterSet possible_defs;
  bool may_define_exec = false;
  bool may_use_special = false;
  bool may_define_special = false;
  bool may_require_memory_order = false;
  bool may_require_program_end = false;
  bool may_require_counter_order = false;
  for (const auto &events : group.state_before.pending.all()) {
    for (const PendingEvent &event : events) {
      if (!counter_may_retire_event(counter, event.counter)) {
        continue;
      }
      if (event.check_uses) {
        possible_uses |= event.regs.get();
      }
      if (event.check_defs) {
        possible_defs |= event.regs.get();
      }
      may_define_exec |= event.check_exec_defs;
      may_use_special |= event.check_uses && event.operands().special_reg.has_value();
      may_define_special |= event.check_defs && event.operands().special_reg.has_value();
      may_require_memory_order |= event.check_memory_order;
      may_require_program_end |= event.check_program_end;
      may_require_counter_order |= event.check_counter_parity_order;
    }
  }

  const bool may_track_xcnt =
      arch == rocjitsu::IsaFamily::Cdna5 &&
      !group.state_before.pending[counter_index(WaitCounterKind::X)].empty();
  const bool may_retire_source = counter == WaitCounterKind::VmVsrc &&
                                 amdgpu::supports_expert_scheduling(arch) &&
                                 expert_waits_enabled(group.state_before);
  const bool track_rdna1_source =
      arch == rocjitsu::IsaFamily::Rdna1 && is_vm_vsrc_primary_counter(counter) &&
      !group.state_before.pending[counter_index(WaitCounterKind::VmVsrc)].empty();
  using Position = std::tuple<size_t, size_t, std::optional<WaitCounterKind>>;
  // At ABI boundaries spend the short search budget on both sides of a
  // branch before a long path can hide a dependency in a nearby caller.
  const size_t max_lookahead_positions =
      function_boundary ? kBoundaryLookaheadLimit : kParityLookaheadLimit;
  std::deque<Position> worklist{{
      *current_cfg_view_index_,
      static_cast<size_t>(std::distance(start_block.instructions.begin(), start_it)),
      std::nullopt,
  }};
  std::set<Position> visited;
  std::set<std::tuple<const Instruction *, std::optional<WaitCounterKind>, bool, uint8_t>>
      dependencies_checked;
  std::optional<CounterParityRequirement> strongest;
  while (!worklist.empty() && visited.size() < max_lookahead_positions) {
    auto [block_index, instruction_index, drained] =
        function_boundary ? worklist.front() : worklist.back();
    if (function_boundary) {
      worklist.pop_front();
    } else {
      worklist.pop_back();
    }
    if (!visited.insert({block_index, instruction_index, drained}).second) {
      continue;
    }

    const CfgBlockView &block = cfg_views_[block_index];
    if (instruction_index >= block.instructions.size()) {
      for (size_t successor : block.successors) {
        worklist.emplace_back(successor, 0, drained);
      }
      continue;
    }

    const CfgInstructionView &view = block.instructions[instruction_index];
    const Instruction &instruction = *view.instruction;
    if (instruction.is_vskip_affected() && view.vector_skip != false) {
      if (!view.vector_skip.has_value()) {
        complete = false;
        return std::nullopt;
      }
      worklist.emplace_back(block_index, instruction_index + 1, drained);
      continue;
    }
    // The explicit wait separates the first looked-ahead bank change from
    // MODE writes. Any later adjacent MODE write itself already drains X.
    if (may_track_xcnt && is_xcnt_drain(instruction)) {
      drained = WaitCounterKind::X;
    }
    // On RDNA1 a primary wait can also cover VM_VSRC. Once a later
    // instruction drains those sources independently, keep looking for
    // primary results without attributing subsequent scalar writes to them.
    if (track_rdna1_source && !drained &&
        cfg_counter_wait(block_index, instruction, WaitCounterKind::VmVsrc, arch) == 0) {
      drained = WaitCounterKind::VmVsrc;
    }
    if (counter == drained) {
      continue;
    }
    const auto wait_count = cfg_counter_wait(block_index, instruction, counter, arch);
    if (wait_count) {
      reached_partial_wait |= *wait_count != 0;
      if (!relative_wait_operand(instruction, arch)) {
        continue;
      }
    }
    if (!reached_expert_completion) {
      if (may_retire_source && instruction.is_waitcnt()) {
        if (const auto fields = cfg_explicit_wait_fields(block_index, instruction, arch)) {
          for (size_t i = 0; i < fields->size(); ++i) {
            reached_expert_completion |=
                (*fields)[i] && is_vm_vsrc_primary_counter(static_cast<WaitCounterKind>(i));
          }
        }
      }
    }

    // A physical VGPR operand uses the bank selected at this instruction. A
    // helper reached through two calls can have different incoming banks.
    const auto index = indexed_cfg_.find({block_index, &instruction});
    const bool indexed_alias =
        legacy_sgpr_aliases_ && instruction.mnemonic().starts_with("s_movrel");
    if (indexed_alias || index != indexed_cfg_.end() ||
        dependencies_checked.emplace(&instruction, drained, view.vgpr_msb.known, view.vgpr_msb.mode)
            .second) {
      // The offset can differ between caller contexts, even with the same
      // VGPR banks. Avoid attributing a wait to the opposite scalar word.
      const auto offset = indexed_alias ? relative_cfg_m0_.find({block_index, &instruction})
                                        : relative_cfg_m0_.end();
      const auto selected_index = index == indexed_cfg_.end() ? GprIndexState{} : index->second;
      const WaitDefUse du = inst_def_use_for_waitcheck(
          instruction, view.vgpr_msb, arch, wavefront_size_,
          offset == relative_cfg_m0_.end() ? ScalarOffsetValues{} : offset->second, selected_index);
      const auto may_depend_on_mask = [&](RegClass cls) {
        return (possible_uses.contains({cls, 0, 1}) &&
                mask_access_halves(cls, instruction, du, WaitcheckAccessKind::Use, arch,
                                   wavefront_size_)) ||
               (possible_defs.contains({cls, 0, 1}) &&
                mask_access_halves(cls, instruction, du, WaitcheckAccessKind::Def, arch,
                                   wavefront_size_));
      };
      const bool may_depend_on_register =
          possible_uses.intersects(du.uses) || possible_defs.intersects(du.defs) ||
          may_depend_on_mask(RegClass::VCC) || may_depend_on_mask(RegClass::EXEC);
      const bool may_depend_on_special =
          (may_use_special &&
           instruction_uses_special(instruction, RegisterRef{RegClass::SCC, 0, 1})) ||
          (may_define_special &&
           instruction_defines_special(instruction, RegisterRef{RegClass::SCC, 0, 1}));
      const bool may_depend_on_exec = may_define_exec && writes_exec_mask(instruction);
      const bool is_barrier = instruction.mnemonic() == "s_barrier";
      const bool is_ds = instruction.mnemonic().starts_with("ds_");
      const bool may_depend_on_order =
          may_require_memory_order ||
          (may_require_program_end && is_program_end(instruction.mnemonic())) ||
          (may_require_counter_order && (is_barrier || is_ds)) ||
          (counter == WaitCounterKind::Ds &&
           instruction.mnemonic().starts_with("s_barrier_signal")) ||
          (may_track_xcnt && counter == WaitCounterKind::X &&
           (is_scalar_prefetch(instruction) || is_vmem_atomic(instruction))) ||
          instruction.mnemonic() == "global_inv" ||
          (amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
           counter == WaitCounterKind::Ds && is_barrier) ||
          (counter == WaitCounterKind::VaVdst && dsdir_wait_va_vdst(instruction));
      if (may_depend_on_register || may_depend_on_special || may_depend_on_exec ||
          may_depend_on_order) {
        std::array<std::optional<CounterParityRequirement>, kCounterCount> requirements;
        collect_counter_parity_requirements(
            group, instruction, du, view.section_offset,
            group.file_offset - group.section_offset + view.section_offset, arch, requirements,
            drained, /*forward_search=*/true, nullptr, selected_index);
        if (const auto &requirement = requirements[counter_index(counter)]) {
          if (CounterParityRequirement::can_improve(strongest, requirement->required_count)) {
            strongest = requirement;
          }
          // Counter-parity auditing is intentionally one-sided. As soon as
          // one guarded dependency requires a value no weaker than the
          // emitted field, this wait cannot be an N > M under-accounting
          // candidate. Avoid scanning the rest of a large CFG solely to
          // discover an even stronger ordinary-hazard requirement.
          if (!strongest->witness_unknown && strongest->required_count <= emitted_count) {
            return strongest;
          }
        }
      }
    }
    if (wait_count || is_program_end(instruction.mnemonic())) {
      continue;
    }
    worklist.emplace_back(block_index, instruction_index + 1, drained);
  }
  if (!worklist.empty()) {
    complete = false;
  }
  return strongest;
}

bool Analyzer::explicit_va_vdst_zero(size_t block, const Instruction &inst,
                                     rocjitsu::IsaFamily arch) const {
  const auto fields = cfg_explicit_wait_fields(block, inst, arch);
  return fields && (*fields)[counter_index(WaitCounterKind::VaVdst)] == 0u;
}

bool Analyzer::tracks_partial_forwarding(rocjitsu::IsaFamily arch) const {
  return wavefront_size_ == 64 &&
         (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5);
}

// An RDNA3 wave64 can partially forward two VGPR operands across a scalar
// EXEC write. Walk backwards on individual CFG paths: combining register
// writers or EXEC from different predecessors would produce a false hazard.
std::optional<CounterParityRequirement>
Analyzer::partial_forwarding_requirement(const Instruction &consumer, uint64_t section_offset,
                                         uint64_t file_offset, std::string_view section_name,
                                         rocjitsu::IsaFamily arch, size_t consumer_block,
                                         const PendingWaitGroup *wait) {
  if (!tracks_partial_forwarding(arch) || !cfg_has_salu_exec_write_ || !is_vector_alu(consumer)) {
    return std::nullopt;
  }
  struct Source {
    RegisterRef reg;
    uint8_t bytes;
    bool operator==(const Source &) const = default;
  };
  std::vector<Source> sources;
  for (int i = 0; i < consumer.num_src_operands(); ++i) {
    const auto *op = consumer.src_operand(i);
    const auto reg = op ? op->to_register_ref() : std::nullopt;
    if (!reg || reg->cls != RegClass::VGPR || !consumer.tracks_explicit_source(i)) {
      continue;
    }
    const Source source{*reg, amdgpu::valu_operand_bytes(consumer, *op, i)};
    if (std::ranges::find(sources, source) == sources.end()) {
      sources.push_back(source);
    }
  }
  if (sources.size() < 2) {
    return std::nullopt;
  }

  const auto &block = cfg_views_[consumer_block];
  const auto pos = std::ranges::lower_bound(block.instructions, section_offset, {},
                                            &CfgInstructionView::section_offset);
  if (pos == block.instructions.end() || pos->instruction != &consumer) {
    return std::nullopt;
  }
  // At most eight preceding VALUs can participate. For each source keep its
  // most recent overlapping VALU writer. LLVM's window is <=4 VALUs after
  // the younger writer and <=2 *between* the two writers.
  constexpr uint8_t unseen = PartialForwardingHistory::kUnseen;
  struct Cursor {
    size_t block;
    size_t end;
    PartialForwardingHistory history;
  };
  std::vector<Cursor> work{{consumer_block,
                            size_t(pos - block.instructions.begin()),
                            {0, unseen, std::vector<uint8_t>(sources.size(), unseen), false}}};
  std::set<std::pair<size_t, PartialForwardingHistory>> at_entry;
  while (!work.empty()) {
    auto [block_index, end, history] = std::move(work.back());
    work.pop_back();
    const auto &view = cfg_views_[block_index];
    bool expired = false;
    while (end && !expired) {
      const auto &entry = view.instructions[--end];
      const Instruction &inst = *entry.instruction;
      if (wait && block_index == wait->cfg_block && entry.section_offset == wait->section_offset) {
        history.crossed_wait = true;
      }
      if (is_va_vdst_expiring_instruction(inst)) {
        expired = true;
        break;
      }
      if (((inst.is_waitcnt() && explicit_va_vdst_zero(block_index, inst, arch)) ||
           dsdir_wait_va_vdst(inst) == 0u) &&
          !(wait && block_index == wait->cfg_block &&
            entry.section_offset >= wait->section_offset &&
            entry.section_offset <= wait->last_wait_section_offset)) {
        expired = true;
        break;
      }
      if (!is_vector_alu(inst)) {
        if (history.exec == unseen && inst.mnemonic().starts_with("s_") && entry.invalidates_exec &&
            std::ranges::any_of(history.writers, [=](uint8_t a) { return a != unseen; })) {
          history.exec = history.age;
        }
        continue;
      }
      const auto du = inst_def_use_for_waitcheck(inst, entry.vgpr_msb, arch, wavefront_size_);
      for (size_t i = 0; i < sources.size(); ++i) {
        if (history.writers[i] != unseen || !du.defs.intersects(sources[i].reg) ||
            (sources[i].bytes != 0xf &&
             !(trans_operand_bytes(inst, sources[i].reg, false, entry.vgpr_msb, arch) &
               sources[i].bytes))) {
          continue;
        }
        history.writers[i] = history.age;
        if (history.exec == unseen || (wait && !history.crossed_wait)) {
          continue;
        }
        const auto post = std::ranges::min(history.writers);
        if (post >= history.exec || post > 4 || history.age - post > 3) {
          continue;
        }
        PendingEvent producer;
        producer.counter = WaitCounterKind::VaVdst;
        producer.section_name = section_name;
        producer.section_offset = entry.section_offset;
        producer.file_offset = file_offset - section_offset + entry.section_offset;
        producer.instruction = producer_text(inst);
        return CounterParityRequirement{
            std::move(producer), sources[i].reg, WaitcheckAccessKind::Use, 0, &consumer,
            section_offset,      file_offset};
      }
      expired = ++history.age > kMaxPartialForwardingWriterAge ||
                (history.age > 4 &&
                 std::ranges::all_of(history.writers, [=](uint8_t a) { return a == unseen; }));
    }
    if (end || expired || !at_entry.emplace(block_index, history).second) {
      continue;
    }
    for (size_t pred : view.predecessors) {
      work.push_back({pred, cfg_views_[pred].instructions.size(), history});
    }
  }
  return std::nullopt;
}

// A wait can guard any consumer reachable while its oldest possible writer
// is still in the eight-VALU window. Reconstruct each candidate on one path
// through this exact wait, so a producer on another arm cannot justify it.
std::optional<CounterParityRequirement> Analyzer::find_partial_forwarding_after_wait(
    const PendingWaitGroup &group, const Instruction &first_consumer, rocjitsu::IsaFamily arch) {
  if (!current_cfg_view_index_ || !cfg_has_salu_exec_write_) {
    return std::nullopt;
  }
  const auto &start = cfg_views_[*current_cfg_view_index_].instructions;
  const auto it = std::ranges::find(start, &first_consumer, &CfgInstructionView::instruction);
  if (it == start.end()) {
    return std::nullopt;
  }
  struct Cursor {
    size_t block;
    size_t index;
    unsigned age;
  };
  std::vector<Cursor> work{{*current_cfg_view_index_, size_t(it - start.begin()), 0}};
  std::map<size_t, unsigned> visited;
  while (!work.empty()) {
    auto [block, index, age] = work.back();
    work.pop_back();
    if (index == 0) {
      const auto [pos, inserted] = visited.try_emplace(block, age);
      if (!inserted && pos->second <= age) {
        continue;
      }
      pos->second = age;
    }
    const auto &view = cfg_views_[block];
    for (; index < view.instructions.size(); ++index) {
      const auto &entry = view.instructions[index];
      const auto &inst = *entry.instruction;
      if (is_va_vdst_expiring_instruction(inst) ||
          (inst.is_waitcnt() && explicit_va_vdst_zero(block, inst, arch)) ||
          dsdir_wait_va_vdst(inst) == 0u) {
        break;
      }
      if (is_vector_alu(inst)) {
        const auto file_offset = group.file_offset - group.section_offset + entry.section_offset;
        if (auto hazard = partial_forwarding_requirement(inst, entry.section_offset, file_offset,
                                                         group.section_name, arch, block, &group)) {
          return hazard;
        }
        if (++age > kMaxPartialForwardingWriterAge) {
          break;
        }
      }
    }
    if (index == view.instructions.size()) {
      for (size_t successor : view.successors) {
        work.push_back({successor, 0, age});
      }
    }
  }
  return std::nullopt;
}

// Keeping an older VM source kind live can prevent a later partial VM_VSRC
// wait from retiring even sources issued after this field. Check the proposed
// thresholds through their common suffix, holding the other fields fixed.
Analyzer::SourceUseComparison
Analyzer::compare_vm_vsrc_uses(const PendingWaitGroup &group, const Instruction &consumer,
                               uint64_t consumer_offset, WaitCounterKind field,
                               uint32_t reference_count, uint32_t candidate_count,
                               rocjitsu::IsaFamily arch) {
  constexpr auto source = WaitCounterKind::VmVsrc;
  const auto source_idx = counter_index(source);
  if (group.state_before.pending[source_idx].empty() &&
      std::ranges::all_of(group.state_before.pending_event_ages[source_idx].values,
                          [](uint8_t age) { return age == kNoPendingEventAge; })) {
    return SourceUseComparison::Preserved;
  }
  PendingState reference = group.state_before;
  PendingState candidate = reference;
  auto fields = group.emitted_counts;
  fields[counter_index(field)] = reference_count;
  (void)apply_wait_fields(reference, fields, arch);
  fields[counter_index(field)] = candidate_count;
  (void)apply_wait_fields(candidate, fields, arch);
  const bool loses_explicit_drain = field == source && reference_count == 0 && candidate_count != 0;
  if (reference == candidate) {
    return SourceUseComparison::Preserved;
  }

  auto block_index = current_cfg_view_index_;
  const CfgBlockView *block = block_index ? &cfg_views_[*block_index] : nullptr;
  // The ordinary checker merges all incoming source kinds before applying
  // a partial VM_VSRC wait. Both trials need the unaffected arms of a join.
  // A backedge can depend on the edited field and needs a new fixed point.
  const auto enter_block = [&](size_t from, size_t to) {
    if (group.cfg_block == to) {
      return false;
    }
    for (size_t pred : cfg_views_[to].predecessors) {
      if (pred == from) {
        continue;
      }
      if (cfg_component_[pred] == cfg_component_[to]) {
        return false;
      }
      merge_into(reference, cfg_outputs_[pred]);
      merge_into(candidate, cfg_outputs_[pred]);
    }
    block = &cfg_views_[to];
    block_index = to;
    return true;
  };
  size_t pos = consumer_offset / sizeof(uint32_t);
  if (block) {
    if (cfg_has_unknown_successor_) {
      return SourceUseComparison::Incomplete;
    }
    if (group.cfg_block && group.cfg_block != current_cfg_view_index_ &&
        !enter_block(*group.cfg_block, *current_cfg_view_index_)) {
      return SourceUseComparison::Incomplete;
    }
    auto start =
        std::ranges::find(block->instructions, &consumer, &CfgInstructionView::instruction);
    if (start == block->instructions.end() || start->section_offset != consumer_offset) {
      return SourceUseComparison::Incomplete;
    }
    pos = static_cast<size_t>(start - block->instructions.begin());
  }
  for (size_t steps = 0; steps < 256; ++steps) {
    uint64_t pc = 0;
    std::unique_ptr<Instruction> decoded;
    const Instruction *inst = nullptr;
    if (block) {
      if (pos == block->instructions.size()) {
        if (block->successors.empty()) {
          return SourceUseComparison::Preserved;
        }
        if (block->successors.size() != 1) {
          return SourceUseComparison::Incomplete;
        }
        if (!enter_block(*block_index, block->successors.front())) {
          return SourceUseComparison::Incomplete;
        }
        pos = 0;
        continue;
      }
      const auto &view = block->instructions[pos++];
      pc = view.section_offset;
      inst = view.instruction;
    } else {
      if (stream_words_.empty()) {
        return SourceUseComparison::Incomplete;
      }
      if (pos >= stream_words_.size()) {
        return SourceUseComparison::Preserved;
      }
      pc = pos * sizeof(uint32_t);
      auto result = decoder_->decode_window(stream_words_.subspan(pos), pc);
      if (result.failed() || !(decoded = std::move(result).value()) || decoded->size() <= 0) {
        return SourceUseComparison::Incomplete;
      }
      inst = decoded.get();
      pos += static_cast<size_t>(decoded->size()) / sizeof(uint32_t);
    }
    // Returning earlier requires equality of all live events and ages,
    // including the counter-only credits used to decide partial retirement.
    if (loses_explicit_drain && pc == consumer_offset &&
        inst->mnemonic() == "ds_atomic_async_barrier_arrive_b64") {
      return SourceUseComparison::AddedUse;
    }
    auto transfer = [&](PendingState &state) {
      using Use = std::tuple<uint64_t, RegClass, uint16_t, uint16_t, WaitcheckAccessKind>;
      std::map<Use, uint32_t> uses;
      const DependencyObserver observe = [&](const PendingEvent &event, RegisterRef reg,
                                             WaitcheckAccessKind access, uint32_t required) {
        if (event.counter == source) {
          const Use use{event.section_offset, reg.cls, reg.index, reg.width, access};
          auto [it, inserted] = uses.try_emplace(use, required);
          if (!inserted) {
            it->second = std::min(it->second, required);
          }
        }
      };
      analyze_instruction(state, *inst, group.section_name, pc,
                          group.file_offset - group.section_offset + pc, arch, false, &observe);
      return uses;
    };
    const auto prior_uses = transfer(reference);
    const auto new_uses = transfer(candidate);
    for (const auto &[use, required] : new_uses) {
      auto prior = prior_uses.find(use);
      if (prior == prior_uses.end() || required < prior->second) {
        return SourceUseComparison::AddedUse;
      }
    }
    if (reference == candidate || is_program_end(inst->mnemonic())) {
      return SourceUseComparison::Preserved;
    }
    if (!block && inst->is_branch()) {
      return SourceUseComparison::Incomplete;
    }
  }
  return SourceUseComparison::Incomplete;
}

std::optional<CounterParityRequirement> Analyzer::find_staged_counter_parity_requirement(
    const PendingWaitGroup &group, const Instruction &first_consumer,
    uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
    rocjitsu::IsaFamily arch, size_t step_limit, bool &complete, bool *guarded_flat_dependency,
    std::optional<uint32_t> weakened_flat_count, StagedWait mode) {
  const bool actual = mode == StagedWait::ApplyField;
  // Mark later issues from backedges separately from requests that crossed
  // the wait. Their counter credits and all companion facets remain live.
  const std::string_view issued_after_wait = actual ? after_wait_section_ : group.section_name;
  const bool staged_vm_vsrc = counter == WaitCounterKind::VmVsrc && group.vm_vsrc_without_field;
  PendingState initial_state = staged_vm_vsrc ? *group.vm_vsrc_without_field : group.state_before;
  if (!staged_vm_vsrc) {
    apply_joint_parity_waits(initial_state, group, counter, actual, arch);
  }
  for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
    const auto companion = static_cast<WaitCounterKind>(i);
    if (companion != counter && group.emitted_counts[i] &&
        !(staged_vm_vsrc && is_vm_vsrc_primary_counter(companion))) {
      apply_counter_parity_wait(initial_state, companion, *group.emitted_counts[i], arch);
    }
  }
  if (actual) {
    WaitFields field{};
    field[counter_index(counter)] = group.emitted_counts[counter_index(counter)];
    (void)apply_wait_fields(initial_state, field, arch);
  }
  const auto &initial_queues = initial_state.pending;
  const bool prefetch_companion = cfg_has_scalar_prefetch_ && counter != WaitCounterKind::X &&
                                  counter_may_retire_event(counter, WaitCounterKind::X) &&
                                  !initial_queues[counter_index(WaitCounterKind::X)].empty();
  auto eligible = [&](const PendingEvent &event) {
    if (actual) {
      return event.section_name != issued_after_wait &&
             counter_may_retire_event(counter, event.counter);
    }
    return event.counter == counter || (prefetch_companion && event.counter == WaitCounterKind::X);
  };
  auto original_event = [&](const PendingEvent &event) -> const PendingEvent * {
    if (!eligible(event)) {
      return nullptr;
    }
    const auto &originals = initial_queues[counter_index(event.counter)];
    auto it = find_event(originals, event);
    return it == originals.end() ? nullptr : &*it;
  };
  auto has_original = [&](const PendingState &state) {
    if (counter == WaitCounterKind::VaVdst &&
        (!state.va_vdst_hazards.hazards.empty() || !state.trans_result_hazards.empty())) {
      return true;
    }
    for (auto kind : {counter, WaitCounterKind::X, WaitCounterKind::VmVsrc}) {
      // In the actual replay, originals sort before issues marked "(after wait)".
      // Within each section eligibility depends only on the counter. Without
      // the marker, a loop can reissue an original and needs the identity lookup.
      const auto &queue = state.pending[counter_index(kind)];
      if (actual ? !queue.empty() && eligible(queue.front())
                 : std::ranges::any_of(queue, original_event)) {
        return true;
      }
    }
    return false;
  };
  if (!has_original(initial_state)) {
    return std::nullopt;
  }
  using Position = std::pair<size_t, size_t>;
  const bool stream = actual && !current_cfg_view_index_ && !stream_words_.empty();
  Position start_position{0, first_consumer_section_offset / sizeof(uint32_t)};
  if (!stream) {
    if (!current_cfg_view_index_ || *current_cfg_view_index_ >= cfg_views_.size() ||
        (counter == WaitCounterKind::VaVdst && !actual &&
         initial_queues[counter_index(counter)].empty() &&
         initial_state.trans_result_hazards.empty())) {
      if (weakened_flat_count || mode != StagedWait::OmitField) {
        complete = false;
      }
      return std::nullopt;
    }
    const auto &start = cfg_views_[*current_cfg_view_index_].instructions;
    auto it = std::ranges::find(start, &first_consumer, &CfgInstructionView::instruction);
    if (it == start.end() || it->section_offset != first_consumer_section_offset) {
      if (weakened_flat_count || mode != StagedWait::OmitField) {
        complete = false;
      }
      return std::nullopt;
    }
    start_position = {*current_cfg_view_index_, static_cast<size_t>(it - start.begin())};
    if (actual && cfg_has_unknown_successor_) {
      complete = false;
    }
    if (actual && counter == WaitCounterKind::VaVdst && tracks_partial_forwarding(arch)) {
      if (auto hazard = find_partial_forwarding_after_wait(group, first_consumer, arch)) {
        return hazard;
      }
    }
  }
  // Only original event identities can justify the field. Their register
  // sets remain fixed, even across loops. Check individual events for
  // implicit accesses and ordering, including X dependencies of VMEM atomics.
  RegisterSet original_registers;
  bool implicit_accesses = false;
  for (const auto &queue : initial_queues.all()) {
    for (const auto &event : queue) {
      if (!eligible(event)) {
        continue;
      }
      const auto &operands = event.operands();
      original_registers |= operands.regs;
      implicit_accesses |= operands.special_reg || operands.exec_halves || operands.vcc_halves ||
                           event.check_exec_defs || event.check_memory_order ||
                           event.check_program_end || event.counter == WaitCounterKind::X;
    }
  }

  // Interior instructions have a single predecessor. Carry their state forward
  // and retain it only at CFG entries, where incoming paths can meet again.
  std::map<Position, PendingState> states;
  std::vector<Position> worklist;
  if (!stream && start_position.second == 0) {
    states.emplace(start_position, initial_state);
  }
  std::optional<CounterParityRequirement> strongest;
  size_t steps = 0;
  std::unique_ptr<StrictWaitTail> tail;

  // Reuse the event buffers for change detection when revisiting block entries.
  PendingState previous;
  auto enqueue = [&](Position position, const PendingState &state) {
    auto [it, inserted] = states.try_emplace(position, state);
    if (inserted) {
      worklist.push_back(position);
      return;
    }
    previous = it->second;
    merge_into(it->second, state);
    if (it->second != previous) {
      // Only allocate the bounded operand cache when a join forces a revisit.
      if (staged_effects_.empty()) {
        constexpr size_t kMaxSlots = 4096;
        const auto words = current_kernel_ ? current_kernel_->code_size / sizeof(uint32_t) : 0;
        staged_effects_.resize(words && words < kMaxSlots ? std::bit_ceil(words) : kMaxSlots);
      }
      worklist.push_back(position);
    }
  };

  PendingState state = initial_state;
  std::optional<Position> linear = start_position;
  while ((linear || !worklist.empty()) && steps++ < step_limit) {
    Position position;
    if (linear) {
      position = *linear;
      linear.reset();
    } else {
      position = worklist.back();
      worklist.pop_back();
      state = states.at(position);
    }
    const auto [block_index, instruction_index] = position;
    std::unique_ptr<Instruction> decoded;
    CfgInstructionView decoded_view;
    Position next{block_index, instruction_index + 1};
    if (stream) {
      if (instruction_index >= stream_words_.size()) {
        continue;
      }
      decoded_view.section_offset = instruction_index * sizeof(uint32_t);
      auto result = decoder_->decode_window(stream_words_.subspan(instruction_index),
                                            decoded_view.section_offset);
      if (result.failed() || !(decoded = std::move(result).value()) || decoded->size() <= 0) {
        complete = false;
        continue;
      }
      decoded_view.instruction = decoded.get();
      next.second = instruction_index + static_cast<size_t>(decoded->size()) / sizeof(uint32_t);
    } else {
      const CfgBlockView &block = cfg_views_[block_index];
      if (instruction_index >= block.instructions.size()) {
        // Consecutive strict checks can reach the same first block exit. With
        // an empty worklist and no saved joins, the entire continuation then
        // starts from this state. The section marker distinguishes original
        // requests from later issues, even through backedges. Original ages
        // only matter if a dependency on an original request is observed.
        // VA_VDST also consults separate producer maps from the initial state.
        if (actual && counter != WaitCounterKind::VaVdst && complete && !strongest &&
            block_index == start_position.first && states.empty() && worklist.empty() &&
            !block.successors.empty()) {
          if (strict_wait_tail_ && strict_wait_tail_->block == block_index &&
              strict_wait_tail_->counter == counter &&
              strict_wait_tail_->prefetch_companion == prefetch_companion &&
              strict_wait_tail_->steps <= step_limit - steps &&
              strict_wait_tail_->at_exit == state) {
            return std::nullopt;
          }
          tail = std::make_unique<StrictWaitTail>(state, block_index, counter, prefetch_companion,
                                                  steps);
        }
        for (size_t successor : block.successors) {
          enqueue({successor, 0}, state);
        }
        continue;
      }
    }
    const auto &view =
        stream ? decoded_view : cfg_views_[block_index].instructions[instruction_index];
    const Instruction &instruction = *view.instruction;
    if (instruction.is_vskip_affected() && state.vector_skip != false) {
      if (!state.vector_skip.has_value()) {
        complete = false;
        return std::nullopt;
      }
      linear = next;
      continue;
    }
    if (!actual && view.section_offset == group.section_offset && position != start_position &&
        cfg_counter_wait(block_index, instruction, counter, arch)) {
      // A loop can reach the same physical field again. While testing a
      // weakened field, keep a superset of its original events around
      // the backedge. The path query applies each actual field and its
      // companions on every visit before admitting a consumer.
      if (weakened_flat_count || mode == StagedWait::CheckQueueAdmission) {
        linear = next;
      }
      continue;
    }

    if (actual && may_apply_embedded_wait(instruction, arch)) {
      // Embedded fields retire their requests before this instruction uses its operands.
      (void)apply_embedded_waitcnt(state, instruction, arch);
    }
    const PendingState *dependency_state = &state;
    // Decoded instructions and allocation bounds are stable within this CFG.
    // Require matching banks and scheduling mode. Always recompute indexed
    // operands, known M0 values and transient stream instructions.
    std::optional<InstructionEffects> local;
    const bool cache =
        !stream && !staged_effects_.empty() && !state.m0.count && state.gpr_index.enabled == false;
    const size_t word = view.section_offset / sizeof(uint32_t);
    auto &slot = cache ? staged_effects_[word & (staged_effects_.size() - 1)] : local;
    if (!slot || slot->instruction != &instruction || slot->banks != state.vgpr_msb ||
        slot->expert != expert_waits_enabled(state)) {
      slot.emplace(*this, state, instruction, arch);
    }
    const auto &effects = *slot;
    const auto &du = effects.registers;
    const auto &current_events = effects.events;
    if (mode != StagedWait::OmitField) {
      apply_admission(state, instruction, current_events, arch, false);
    }
    const bool prefetch = arch == rocjitsu::IsaFamily::Cdna5 && is_scalar_prefetch(instruction);
    if (prefetch && state.prefetch_enabled == false) {
      analyze_instruction(state, instruction, issued_after_wait, view.section_offset,
                          group.file_offset - group.section_offset + view.section_offset, arch,
                          /*emit_diagnostics=*/false);
      linear = next;
      continue;
    }
    std::optional<PendingState> xcnt_adjusted_state;
    if (!prefetch && std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
          return event.counter == WaitCounterKind::X;
        })) {
      xcnt_adjusted_state.emplace(state);
      apply_implicit_xcnt_ordering(*xcnt_adjusted_state, instruction, du, current_events, arch);
      dependency_state = &*xcnt_adjusted_state;
    }
    if (counter == WaitCounterKind::VaVdst) {
      auto hazard =
          trans_result_requirement(state, instruction, du, arch, view.section_offset,
                                   group.file_offset - group.section_offset + view.section_offset,
                                   actual ? nullptr : &group);
      if (hazard) {
        if (stream) {
          hazard->consumer = nullptr;
        }
        return hazard;
      }
    }
    if (actual && counter == WaitCounterKind::VaVdst) {
      if (expert_waits_enabled(state) && dsdir_wait_va_vdst(instruction)) {
        du.defs.for_each([&](RegisterRef ref) {
          if (ref.cls != RegClass::VGPR) {
            return;
          }
          for (bool trans : {true, false}) {
            const auto &originals = initial_state.va_vdst_hazards.hazards;
            const auto it = originals.find({ref.index, trans});
            if (it == originals.end() ||
                !state.va_vdst_hazards.contains_producer(ref.index, it->second.producer)) {
              continue;
            }
            const uint32_t count = trans ? 0u : it->second.age;
            if (strongest && strongest->required_count <= count) {
              continue;
            }
            PendingEvent source;
            source.counter = counter;
            source.section_offset = it->second.producer.section_offset;
            strongest = CounterParityRequirement{source,
                                                 ref,
                                                 WaitcheckAccessKind::Def,
                                                 count,
                                                 &instruction,
                                                 view.section_offset,
                                                 group.file_offset - group.section_offset +
                                                     view.section_offset};
          }
        });
      }
    }
    auto record_if_original = [&](const PendingEvent &event, RegisterRef reg,
                                  WaitcheckAccessKind access) {
      const PendingEvent *original = original_event(event);
      if (original) {
        tail.reset();
      }
      if (!original || (actual && reg.cls == RegClass::VGPR &&
                        scratch_access_excludes_flat_result(event, instruction, arch))) {
        return;
      }
      std::optional<uint32_t> threshold;
      if (original->counter == counter) {
        threshold = dependency_required_count(initial_state, *original, arch).value();
      } else {
        threshold = implied_counter_requirement(initial_state, *original, counter, arch);
      }
      if (!threshold) {
        return;
      }
      const uint32_t required_count = *threshold;
      if (CounterParityRequirement::can_improve(strongest, required_count)) {
        CounterParityRequirement candidate{*original,
                                           reg,
                                           access,
                                           required_count,
                                           &instruction,
                                           view.section_offset,
                                           group.file_offset - group.section_offset +
                                               view.section_offset};
        if (weakened_flat_count) {
          const auto witness =
              guarded_flat_wait_witness(group, candidate, arch, *weakened_flat_count);
          if (!witness) {
            complete = false;
          } else if (*witness) {
            strongest = std::move(candidate);
          }
          return;
        }
        // A merged zero can belong to an older conditional FLAT. Check this
        // event before stopping, so another operand or later partial wait
        // can still establish a real zero-count dependency.
        const auto witness = stream ? std::optional<bool>{true}
                             : actual
                                 ? has_cfg_path_with_event_pending(
                                       event, view.section_offset, arch,
                                       relative_wait_operand(instruction, arch) != nullptr,
                                       access_requires_active_lane(instruction, reg), 0, {},
                                       guarded_lane_operand(event, instruction, reg, access, arch))
                                 : cross_lane_parity_witness(group, candidate, arch);
        if (stream) {
          candidate.consumer = nullptr; // The decoded stream instruction is temporary.
        }
        if (actual && !witness) {
          complete = false;
        }
        if (witness == false ||
            prolog_flat_lacks_zero_witness(group, counter, emitted_count, arch, candidate)) {
          if (guarded_flat_dependency) {
            *guarded_flat_dependency = true;
          }
        } else {
          candidate.witness_unknown =
              !witness.has_value() ||
              uncertain_indexed_access(instruction, reg, access, state.gpr_index);
          if (!stream && counter == event.counter &&
              !refine_guarded_load_count(group, arch, candidate)) {
            return;
          }
          if (actual && candidate.witness_unknown) {
            complete = false;
          }
          if (CounterParityRequirement::can_improve(strongest, candidate.required_count)) {
            strongest = std::move(candidate);
          }
        }
      }
    };
    if (prefetch && (counter == WaitCounterKind::X || prefetch_companion)) {
      for (const auto &event : state.pending[counter_index(WaitCounterKind::X)]) {
        record_if_original(event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder);
      }
    }
    // MOVREL dependencies can additionally replay instructions on incoming edges.
    const bool relative_load = instruction.mnemonic().starts_with("v_movrel");
    if (relative_load || implicit_accesses || original_registers.intersects(du.uses) ||
        original_registers.intersects(du.defs)) {
      visit_dependencies(
          *dependency_state, instruction, du, current_events, arch,
          [&](const PendingEvent &event, RegisterRef reg, WaitcheckAccessKind access, uint32_t) {
            if ((actual || event.counter == counter) &&
                !(event.counter == WaitCounterKind::X && arch == rocjitsu::IsaFamily::Cdna5 &&
                  is_xcnt_drain(instruction, state.vgpr_msb_setreg_hazard))) {
              record_if_original(event, reg, access);
            }
          });
    }

    // Compiler barrier/fence policy can explain the strength of an adjacent wait.
    // It does not create a later operand use of each outstanding register result.
    if (!actual && amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
        instruction.mnemonic() == "s_barrier" && counter == WaitCounterKind::Ds) {
      for (const PendingEvent &event :
           dependency_state->pending[counter_index(WaitCounterKind::Ds)]) {
        if (event.kind != WaitEventKind::Smem) {
          record_if_original(event, RegisterRef{RegClass::PC, 0, 1},
                             WaitcheckAccessKind::MemoryOrder);
        }
      }
    }
    if (instruction.mnemonic() == "s_barrier" || instruction.mnemonic().starts_with("ds_")) {
      for (const PendingEvent &event : dependency_state->pending[counter_index(counter)]) {
        if (event.check_counter_parity_order) {
          record_if_original(event, RegisterRef{RegClass::PC, 0, 1},
                             WaitcheckAccessKind::MemoryOrder);
        }
      }
    }
    if (strongest && !strongest->witness_unknown &&
        (weakened_flat_count || strongest->required_count <= emitted_count)) {
      return strongest;
    }

    if (actual) {
      if (auto fields = relative_cfg_waits_.find({block_index, &instruction});
          fields != relative_cfg_waits_.end()) {
        (void)apply_wait_fields(state, fields->second, arch);
      }
    }
    analyze_instruction(state, instruction, issued_after_wait, view.section_offset,
                        group.file_offset - group.section_offset + view.section_offset, arch,
                        /*emit_diagnostics=*/false, nullptr, &effects);
    if (is_program_end(instruction.mnemonic())) {
      continue;
    }

    if (actual && counter == WaitCounterKind::VaVdst) {
      std::erase_if(state.va_vdst_hazards.hazards, [&](const auto &entry) {
        return !initial_state.va_vdst_hazards.contains_producer(entry.first.first,
                                                                entry.second.producer);
      });
    }
    if (counter == WaitCounterKind::VaVdst) {
      // A measured LDS_DIRECT wait is embedded in the first consumer.
      // Omit its drain, but keep the rest of that instruction's effects.
      if (!actual && position == start_position &&
          view.section_offset == group.last_wait_section_offset &&
          dsdir_wait_va_vdst(instruction) == 0u) {
        state.trans_result_hazards = initial_state.trans_result_hazards;
      }
      // Later TRANS instructions age earlier results. Their own results
      // cannot justify a field that preceded their issue.
      std::erase_if(state.trans_result_hazards, [&](const auto &entry) {
        return !initial_state.trans_result_hazards.contains(entry.first);
      });
    }
    if (!has_original(state)) {
      continue;
    }
    if (stream && instruction.is_branch()) {
      complete = false;
      continue;
    }
    linear = next;
  }
  if (linear || !worklist.empty()) {
    complete = false;
  }
  if (tail && complete) {
    tail->steps = steps - tail->steps;
    strict_wait_tail_ = std::move(tail);
  }
  return strongest;
}

bool Analyzer::guarded_gfx11_flat_result(WaitCounterKind counter, rocjitsu::IsaFamily arch,
                                         const CounterParityRequirement &requirement) const {
  return current_kernel_ && cfg_has_exec_guards_ &&
         (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
         (counter == WaitCounterKind::Ds ||
          (counter == WaitCounterKind::Load && wavefront_size_ == 32)) &&
         requirement.event.counter == counter &&
         requirement.event.kind == WaitEventKind::FlatLoad && requirement.reg.cls == RegClass::VGPR;
}

std::optional<bool> Analyzer::guarded_flat_wait_witness(const PendingWaitGroup &group,
                                                        const CounterParityRequirement &candidate,
                                                        rocjitsu::IsaFamily arch, uint32_t count) {
  return has_cfg_path_with_event_pending(
      candidate.event, candidate.consumer_section_offset, arch, false,
      access_requires_active_lane(*candidate.consumer, candidate.reg), 0,
      WaitRange{group.section_offset, group.last_wait_section_offset, count},
      guarded_lane_operand(candidate.event, *candidate.consumer, candidate.reg, candidate.access,
                           arch));
}

// A VCCZ fallthrough cannot consume a producer whose every route to the
// branch sets the captured wave32 mask to zero. Qualify the field at its
// incoming edge, before any counter threshold or consumer operand applies.
bool Analyzer::producer_skips_masked_parity_wait(const PendingWaitGroup &group,
                                                 const PendingEvent &event,
                                                 rocjitsu::IsaFamily arch) {
  if (!current_kernel_ || !amdgpu::supports_expert_scheduling(arch) || wavefront_size_ != 32 ||
      event.counter != WaitCounterKind::VaVdst || cfg_has_unknown_successor_ ||
      path_mask_inputs_.empty() || !group.cfg_block || *group.cfg_block >= cfg_views_.size()) {
    return false;
  }
  const auto &wait = cfg_views_[*group.cfg_block];
  if (wait.is_entry || wait.predecessors.size() != 1) {
    return false;
  }
  const auto guard_index = wait.predecessors.front();
  const auto &guard = cfg_views_[guard_index];
  if (guard.is_entry || guard.successors.size() != 2 || guard.instructions.empty() ||
      guard.instructions.size() > 64 || guard.block->end_offset() != wait.block->start_offset() ||
      guard.instructions.back().instruction->mnemonic() != "s_cbranch_vccz" ||
      guard.predecessors.empty() || guard.predecessors.size() > 8) {
    return false;
  }
  // Only the last VCC write matters. The scalar input may be overwritten
  // after the AND without changing the branch.
  const auto writer = std::ranges::find_if(guard.instructions | std::views::reverse,
                                           &CfgInstructionView::invalidates_vcc_condition);
  if (writer == guard.instructions.rend()) {
    return false;
  }
  const auto &mask = *writer->instruction;
  if (mask.mnemonic() != "s_and_b32" ||
      !low_selector(mask.dst_operand(0), amdgpu::kVccSelectorFirst)) {
    return false;
  }
  const bool exec_first = low_selector(mask.src_operand(0), amdgpu::kExecSelectorFirst);
  if (!exec_first && !low_selector(mask.src_operand(1), amdgpu::kExecSelectorFirst)) {
    return false;
  }
  const auto input = mask.src_operand(exec_first ? 1 : 0)->to_register_ref();
  if (!input || input->cls != RegClass::SGPR || input->width != 1 ||
      input->index >= valu_source_mask_writes_.size() ||
      valu_source_mask_writes_.test(input->index)) {
    return false;
  }
  const auto clobbers = [](const CfgInstructionView &view) {
    const auto &inst = *view.instruction;
    return (inst.flags() & INDIRECT_CALL) || inst.mnemonic().starts_with("s_call") ||
           inst.mnemonic().starts_with("s_movrel");
  };
  const auto writes_input = [&](const CfgInstructionView &view) {
    const auto defs = path_scalar_defs(view);
    return std::ranges::find(defs, input->index) != defs.end();
  };
  if (std::ranges::any_of(guard.instructions, clobbers) ||
      std::any_of(guard.instructions.begin(), writer.base() - 1, writes_input)) {
    return false;
  }
  const auto blocks = cfg_block_indices_containing(event.section_offset);
  if (blocks.empty() || std::ranges::find(blocks, guard_index) != blocks.end() ||
      std::ranges::find(blocks, *group.cfg_block) != blocks.end()) {
    return false;
  }
  const auto reachable = reachable_blocks(blocks, true);
  for (size_t pred : guard.predecessors) {
    if (!(*reachable)[pred]) {
      continue;
    }
    const auto &arm = cfg_views_[pred];
    if (arm.instructions.size() > 64) {
      return false;
    }
    bool zero = false;
    for (const auto &view : arm.instructions | std::views::reverse) {
      if (clobbers(view)) {
        return false;
      }
      if (writes_input(view)) {
        const auto &inst = *view.instruction;
        const auto *src = inst.src_operand(0);
        zero = !view.scalar_destination_pending && inst.mnemonic() == "s_mov_b32" && src &&
               src->const_value() == 0;
        break;
      }
    }
    if (!zero) {
      return false;
    }
  }
  return true;
}

bool Analyzer::wait_in_repeated_exec_region(const PendingWaitGroup &group,
                                            rocjitsu::IsaFamily arch) const {
  if (!cfg_has_repeated_exec_filter_ || !group.cfg_block) {
    return false;
  }
  const auto first_arm_has_wait = [&](size_t arm) {
    return std::ranges::any_of(cfg_views_[arm].instructions, [&](const auto &view) {
      return view.instruction->mnemonic() == "s_wait_alu" &&
             cfg_counter_wait(arm, *view.instruction, WaitCounterKind::VaVdst, arch).has_value();
    });
  };
  size_t block = *group.cfg_block;
  const auto &measured = cfg_views_[block];
  if (measured.successors.size() == 1 &&
      cfg_views_[measured.successors.front()].repeated_exec_filter_arm == block) {
    return first_arm_has_wait(block);
  }

  // A branch-only block with one incoming and one outgoing edge forwards
  // the guarded fallthrough without changing its state. Bound cyclic walks.
  for (size_t hops = 0; hops < cfg_views_.size(); ++hops) {
    const auto &current = cfg_views_[block];
    if (current.is_entry || current.predecessors.size() != 1) {
      return false;
    }
    const size_t predecessor = current.predecessors.front();
    const auto &previous = cfg_views_[predecessor];
    if (previous.repeated_exec_filter_arm &&
        previous.block->end_offset() == current.block->start_offset()) {
      return first_arm_has_wait(*previous.repeated_exec_filter_arm);
    }
    if (previous.instructions.size() != 1 || previous.successors.size() != 1 ||
        previous.instructions.front().instruction->mnemonic() != "s_branch") {
      return false;
    }
    block = predecessor;
  }
  return false;
}

std::optional<bool> Analyzer::cross_lane_parity_witness(const PendingWaitGroup &group,
                                                        const CounterParityRequirement &requirement,
                                                        rocjitsu::IsaFamily arch) {
  const auto operand = guarded_lane_operand(requirement.event, *requirement.consumer,
                                            requirement.reg, requirement.access, arch);
  if (!group.emitted_counts[counter_index(requirement.event.counter)]) {
    return true;
  }
  if (producer_skips_masked_parity_wait(group, requirement.event, arch)) {
    return false;
  }
  // A DS result cannot justify a stronger later field if every active
  // path already drained the result through one of two masked arms.
  if (rdna1_saved_exec_enabled_ && current_kernel_ && cfg_has_exec_guards_ &&
      requirement.event.kind == WaitEventKind::Ds &&
      requirement.event.counter == WaitCounterKind::Ds && requirement.reg.cls == RegClass::VGPR &&
      requirement.required_count > *group.emitted_counts[counter_index(WaitCounterKind::Ds)] &&
      has_cfg_path_with_event_pending(requirement.event, group.section_offset, arch,
                                      /*before_target=*/true, /*requires_active_lane=*/true, 0, {},
                                      {}, /*scalar_full_drains_only=*/true, false, {}, {}, {},
                                      /*source_lookback=*/0) == false) {
    return false;
  }
  const bool scratch =
      requirement.reg.cls == RegClass::VGPR && has_guarded_scratch_result(requirement.event);
  const bool active =
      operand.has_value() || access_requires_active_lane(*requirement.consumer, requirement.reg);
  // Reapplying the same EXEC filter can correlate the two guarded arms.
  // Replay paths that execute the measured VA field with that field disabled.
  const bool repeated_exec_wait = active && requirement.event.counter == WaitCounterKind::VaVdst &&
                                  wait_in_repeated_exec_region(group, arch);
  // An issued slot closes the source-read window and allows VALU
  // forwarding. Memory reads still require the result to reach the VGPR.
  const bool trans_slot = !cfg_has_unknown_successor_ &&
                          is_short_cdna5_trans_event(requirement.event, arch) &&
                          (!requirement.event.check_uses || (requirement.consumer->flags() & VALU));
  // After the slot, a full overwrite can replace the result on every
  // lane used by a later memory operand. Replay the same mask proof as
  // the missing-wait check before choosing the limiting dependency.
  const bool trans_overwrite =
      !cfg_has_unknown_successor_ && !trans_slot &&
      tracks_short_trans_overwrite(requirement.event, *requirement.consumer, requirement.reg,
                                   requirement.access, arch);
  if (!operand && !scratch && !repeated_exec_wait && !trans_slot && !trans_overwrite) {
    return true;
  }
  // The emitted wait can itself retire the producer. Remove just this
  // field when testing its candidate consumer; all later waits still apply.
  const auto pending = has_cfg_path_with_event_pending(
      requirement.event, requirement.consumer_section_offset, arch, false,
      active || trans_overwrite, 0,
      WaitRange{group.section_offset, group.last_wait_section_offset,
                *counter_no_wait_value(arch, requirement.event.counter).value()},
      operand, false, false, {}, {},
      trans_overwrite ? std::optional{requirement.access} : std::nullopt);
  if (pending == true && operand && operand->first_lane) {
    // The age from a different path can be smaller. Check that one
    // count weaker leaves this physical lane pending on the read path.
    const auto encoded = group.emitted_counts[counter_index(requirement.event.counter)];
    if (has_cfg_path_with_event_pending(
            requirement.event, requirement.consumer_section_offset, arch, false, active, 0,
            WaitRange{group.section_offset, group.last_wait_section_offset,
                      requirement.required_count + 1, encoded},
            operand) != true) {
      return std::nullopt;
    }
  }
  // Keep the original witness if the extra path proof was bounded.
  if (!operand && !scratch) {
    return pending.value_or(true);
  }
  return pending;
}

bool Analyzer::has_guarded_scratch_result(const PendingEvent &event) const {
  return cfg_has_scratch_zero_exit_ && event.counter == WaitCounterKind::Load &&
         event.instruction.str().starts_with("scratch_load");
}

bool Analyzer::prolog_flat_lacks_zero_witness(const PendingWaitGroup &group,
                                              WaitCounterKind counter, uint32_t emitted_count,
                                              rocjitsu::IsaFamily arch,
                                              const CounterParityRequirement &requirement) {
  return group.non_entry_function_prolog && emitted_count == 0 && requirement.required_count == 0 &&
         guarded_gfx11_flat_result(counter, arch, requirement) &&
         !has_cfg_path_with_event_pending(
              requirement.event, requirement.consumer_section_offset, arch,
              /*before_target=*/false,
              access_requires_active_lane(*requirement.consumer, requirement.reg),
              /*minimum_younger=*/0,
              WaitRange{group.section_offset, group.last_wait_section_offset, 1},
              guarded_lane_operand(requirement.event, *requirement.consumer, requirement.reg,
                                   requirement.access, arch))
              .value_or(false);
}

bool Analyzer::refine_guarded_flat_requirement(
    const PendingWaitGroup &group, const Instruction &first_consumer,
    uint64_t first_consumer_offset, WaitCounterKind counter, uint32_t emitted_count,
    rocjitsu::IsaFamily arch, std::optional<CounterParityRequirement> &requirement) {
  if (!guarded_gfx11_flat_result(counter, arch, *requirement) ||
      group.state_before.pending[counter_index(counter)].size() != 1 ||
      group.last_wait_section_offset != group.section_offset ||
      requirement->required_count <= emitted_count) {
    return true;
  }
  if (wavefront_size_ != 32 && (requirement->consumer_section_offset != first_consumer_offset ||
                                requirement->access != WaitcheckAccessKind::Use)) {
    return true;
  }

  const uint32_t no_wait = *counter_no_wait_value(arch, counter).value();
  uint32_t safe = requirement->required_count;
  // With one original result, every consumer is safe if the weakened
  // field still retires this result on every path reaching the wait.
  auto retires = [&](uint32_t count) {
    return has_cfg_path_with_event_pending(requirement->event, group.section_offset, arch,
                                           /*before_target=*/true, /*requires_active_lane=*/true,
                                           count) == false;
  };
  if (safe + 1 < no_wait && retires(safe + 1)) {
    ++safe;
    uint32_t upper = no_wait;
    while (safe + 1 < upper) {
      const uint32_t middle = safe + (upper - safe) / 2;
      if (retires(middle)) {
        safe = middle;
      } else {
        upper = middle;
      }
    }
    requirement->required_count = safe;
  }
  if (wavefront_size_ != 32 ||
      guarded_flat_wait_witness(group, *requirement, arch, safe + 1) != false) {
    return true;
  }

  // This particular access cannot see the result at safe+1. Another
  // register use, overwrite or ordering constraint may still require it.
  // Follow the original issue through later waits and every successor.
  auto witness = [&](uint32_t count, bool &complete) {
    return find_staged_counter_parity_requirement(group, first_consumer, first_consumer_offset,
                                                  counter, emitted_count, arch,
                                                  kParityLookaheadLimit, complete, nullptr, count);
  };
  uint32_t lower = safe;
  uint32_t upper = no_wait;
  bool complete = true;
  auto surviving = witness(upper, complete);
  if (!surviving) {
    if (!complete) {
      return false;
    }
    requirement.reset();
    return true;
  }
  while (lower + 1 < upper) {
    const uint32_t middle = lower + (upper - lower) / 2;
    complete = true;
    if (auto found = witness(middle, complete)) {
      upper = middle;
      surviving = std::move(found);
    } else if (complete) {
      lower = middle;
    } else {
      break;
    }
  }
  surviving->required_count = lower;
  requirement = std::move(surviving);
  return true;
}

// Check every potential dependency, including producers omitted from
// the bounded pool of equal-count constant VGPR overwrites.
bool Analyzer::excludes_load_overwrite_dependencies(const PendingWaitGroup &group,
                                                    const CounterParityRequirement &overwrite,
                                                    rocjitsu::IsaFamily arch) {
  constexpr auto counter = WaitCounterKind::Load;
  if (!current_kernel_ || cfg_has_unknown_successor_ || !group.cfg_block ||
      group.section_offset != group.last_wait_section_offset ||
      overwrite.event.counter != counter ||
      !amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) ||
      isa_properties(arch).mode_has_gpr_idx_en) {
    return false;
  }
  const auto &state = group.state_before;
  const auto &loads = state.pending[counter_index(counter)];
  if (std::ranges::any_of(loads, [](const auto &event) {
        return event.kind != WaitEventKind::VmemNoSamplerLoad;
      })) {
    return false;
  }
  const auto &block = cfg_views_[*group.cfg_block].instructions;
  const auto move = std::ranges::lower_bound(block, overwrite.consumer_section_offset, {},
                                             &CfgInstructionView::section_offset);
  if (move == block.end() || move->instruction != overwrite.consumer) {
    return false;
  }
  auto drain = move + 1;
  if (drain != block.end() && drain->instruction->mnemonic() == "s_mov_b32" &&
      !drain->invalidates_exec) {
    ++drain;
  }
  if (drain == block.end() || drain->instruction->mnemonic() != "s_waitcnt" ||
      cfg_counter_wait(*group.cfg_block, *drain->instruction, counter, arch) != 0) {
    // Without a full drain, a later operand may still need any result
    // present at the wait. Prove that none can reach it from an active
    // issue. The wait itself can execute even with empty EXEC.
    constexpr size_t kMaxConditionalLoads = 16;
    if (loads.empty() || loads.size() > kMaxConditionalLoads ||
        !state.pending[counter_index(WaitCounterKind::VmVsrc)].empty() ||
        !state.pending[counter_index(WaitCounterKind::X)].empty()) {
      return false;
    }
    const auto excluded = [&](const PendingEvent &event) {
      return !event.present_on_all_paths &&
             has_cfg_path_with_event_pending(event, group.section_offset, arch,
                                             /*before_target=*/true,
                                             /*requires_active_lane=*/true) == false;
    };
    // Dominance proofs can depend on the caller. Keep the original order
    // if multiple CFG views can share the cached result for this wait.
    if (loads.size() == 1 || has_shared_cfg_contexts(group.section_offset)) {
      return std::ranges::all_of(loads, excluded);
    }
    // Try later instructions first. Their requests often survive earlier
    // drains, and any live or unresolved request rules out the exclusion.
    return std::ranges::none_of(loads, &PendingEvent::present_on_all_paths) &&
           std::ranges::all_of(loads | std::views::reverse, excluded);
  }
  const WaitRange omitted{group.section_offset, group.last_wait_section_offset,
                          *counter_no_wait_value(arch, counter).value()};
  size_t checked = 0;
  for (auto it = move; it != drain; ++it) {
    const auto &instruction = *it->instruction;
    const auto du = inst_def_use_for_waitcheck(instruction, state.vgpr_msb, arch, wavefront_size_,
                                               state.m0, state.gpr_index);
    bool unresolved = false;
    visit_dependencies(
        state, instruction, du, {}, arch,
        [&](const PendingEvent &event, RegisterRef reg, WaitcheckAccessKind access, uint32_t) {
          if (unresolved || !counter_may_retire_event(counter, event.counter)) {
            return;
          }
          // An implied source wait or any different operand keeps the field
          // indeterminate. Only exclude this exact overwrite on all its paths.
          unresolved = it != move || event.counter != counter || reg != overwrite.reg ||
                       access != WaitcheckAccessKind::Def ||
                       ++checked > kMaxParityAlternatives + 1 ||
                       has_cfg_path_with_event_pending(event, it->section_offset, arch, false, true,
                                                       0, omitted) != false;
        });
    if (unresolved) {
      return false;
    }
  }
  return checked != 0;
}

bool Analyzer::has_shared_wait_contexts(uint64_t field_offset) const {
  return defer_shared_parity_finalization_ || has_shared_cfg_contexts(field_offset);
}

void Analyzer::record_indeterminate_wait_group(const PendingWaitGroup &group) {
  ++report_.counter_parity_indeterminate_groups;
  // An unaudited context can require a stronger wait than every audited
  // caller. Veto relaxation at the instruction supplying each field.
  for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
    const auto offset = group.field_offsets[i];
    if (group.emitted_counts[i] && has_shared_wait_contexts(offset)) {
      const auto key =
          std::tuple{offset, static_cast<WaitCounterKind>(i), *group.emitted_counts[i]};
      shared_parity_[key].cannot_relax = true;
    }
  }
}

void Analyzer::audit_counter_parity_group(PendingWaitGroup &group, const Instruction &consumer,
                                          uint64_t consumer_section_offset,
                                          uint64_t consumer_file_offset, rocjitsu::IsaFamily arch) {
  if (consumer.is_vskip_affected() && group.state_before.vector_skip != false) {
    record_indeterminate_wait_group(group);
    return;
  }
  // Searches that omit or adjust a wait can share the other counters.
  group.state_before.pending.freeze();
  // Only direct VM_VSRC attribution uses the state with its field omitted.
  // Apply the primary waits in encoded order to preserve FLAT route checks.
  if (group.emitted_counts[counter_index(WaitCounterKind::VmVsrc)] &&
      !group.vm_vsrc_companions.empty()) {
    group.vm_vsrc_without_field = std::make_unique<PendingState>(group.state_before);
    for (const auto &fields : group.vm_vsrc_companions) {
      (void)apply_wait_fields(*group.vm_vsrc_without_field, fields, arch);
    }
  }

  std::array<std::optional<CounterParityRequirement>, kCounterCount> strongest_requirements;
  CounterParityAlternatives alternatives;
  const WaitDefUse du =
      inst_def_use_for_waitcheck(consumer, group.state_before.vgpr_msb, arch, wavefront_size_,
                                 group.state_before.m0, group.state_before.gpr_index);
  collect_counter_parity_requirements(group, consumer, du, consumer_section_offset,
                                      consumer_file_offset, arch, strongest_requirements, {}, false,
                                      &alternatives);

  bool group_indeterminate = false;
  for (size_t counter_idx = 0; counter_idx < group.emitted_counts.size(); ++counter_idx) {
    if (!group.emitted_counts[counter_idx]) {
      continue;
    }
    const auto counter = static_cast<WaitCounterKind>(counter_idx);
    const auto no_wait = counter_no_wait_value(arch, counter).value();
    const bool ordered_result_counter =
        (arch == rocjitsu::IsaFamily::Cdna4 && counter == WaitCounterKind::Ds) ||
        (arch == rocjitsu::IsaFamily::Cdna5 && counter == WaitCounterKind::Load);
    if (!no_wait) {
      continue;
    }
    const uint32_t emitted_count = *group.emitted_counts[counter_idx];

    auto &requirement = strongest_requirements[counter_idx];
    // LLVM inserts zero waits on legacy result counters at non-entry
    // boundaries. Its split-counter ABI also excludes STORE, X, ASYNC and
    // TENSOR. Only LLVM's actual entry and return fields get the short
    // boundary search and policy attribution.
    const bool function_boundary_policy =
        emitted_count == 0 && counter != WaitCounterKind::Store && counter != WaitCounterKind::X &&
        counter != WaitCounterKind::Async && counter != WaitCounterKind::Tensor &&
        (group.non_entry_function_prolog || is_non_entry_function_return(consumer));
    // The caller's continuation can reach the same native instruction both
    // after a return and from an ordinary branch. One qualifying path can
    // require the encoded field even if another path arrived with no work.
    const auto field_offset = group.field_offsets[counter_idx];
    const bool shared = function_boundary_policy || has_shared_wait_contexts(field_offset);
    const auto key = std::tuple{field_offset, counter, emitted_count};
    if (!shared || !std::exchange(shared_parity_[key].checked, true)) {
      ++report_.counter_parity_fields_checked;
    }
    auto mark_exact = [&] {
      if (shared) {
        shared_parity_.at(key).exact = true;
      } else {
        ++report_.counter_parity_exact;
      }
    };
    const auto mark_indeterminate = [&] {
      if (shared) {
        shared_parity_.at(key).cannot_relax = true;
      }
      group_indeterminate = true;
    };
    // A previous global write/atomic may need to reach L2 before WB, and
    // a following global read may need to wait for INV itself to complete.
    // A release may also wait for GLOBAL_WB or BUFFER_WBL2 itself.
    if (emitted_count == 0 && (!requirement || requirement->required_count != 0) &&
        (gfx12_cache_wait_matches(group, consumer, counter, arch) ||
         legacy_buffer_wbl2_wait_matches(group, counter, arch))) {
      mark_exact();
      continue;
    }
    if (!requirement && counter == WaitCounterKind::VaVdst && tracks_partial_forwarding(arch)) {
      requirement = find_partial_forwarding_after_wait(group, consumer, arch);
    }
    bool boundary_policy_fallback = false;
    bool guarded_flat_dependency = false;
    bool unexamined_partial = false;
    bool reached_expert_completion = false;
    const bool trans_results =
        counter == WaitCounterKind::VaVdst && !group.state_before.trans_result_hazards.empty();
    if ((trans_results || has_counter_parity_candidate(group.state_before, counter)) &&
        (!requirement || requirement->witness_unknown ||
         requirement->required_count > emitted_count)) {
      bool lookahead_complete = true;
      bool reached_partial_wait = false;
      // GFX1250 implicitly drains the preceding translation class at a
      // VMEM/SMEM switch. Completion waits can also retire a prefix of X.
      // Carry the original events through those instructions before naming
      // a later register as the reason for the explicit X field.
      const bool track_translations =
          arch == rocjitsu::IsaFamily::Cdna5 && counter == WaitCounterKind::X;
      const auto forward_requirement =
          (track_translations || trans_results)
              ? find_staged_counter_parity_requirement(group, consumer, consumer_section_offset,
                                                       counter, emitted_count, arch,
                                                       kParityLookaheadLimit, lookahead_complete)
              : find_forward_counter_parity_requirement(
                    group, consumer, consumer_section_offset, counter, emitted_count, arch,
                    function_boundary_policy, lookahead_complete, reached_partial_wait,
                    reached_expert_completion);
      if (!lookahead_complete) {
        if (function_boundary_policy) {
          boundary_policy_fallback = true;
        } else {
          mark_indeterminate();
          continue;
        }
      }
      if (forward_requirement &&
          CounterParityRequirement::can_improve(requirement, forward_requirement->required_count)) {
        requirement = forward_requirement;
      }
      // For an emitted zero, only a reachable partial wait can hide an
      // additional dependency beyond the forward search's stopping point.
      // A bounded ABI search without a prefix dependency retains its policy
      // diagnostic. A different caller may still propose a weaker count.
      const bool guarded_prolog_partial =
          !requirement && reached_partial_wait && group.non_entry_function_prolog &&
          (counter == WaitCounterKind::Ds ||
           (counter == WaitCounterKind::Load && wavefront_size_ == 32)) &&
          current_kernel_ && cfg_has_exec_guards_ &&
          (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
          std::ranges::any_of(group.state_before.pending[counter_idx], [](const PendingEvent &e) {
            return e.kind == WaitEventKind::FlatLoad && !e.present_on_all_paths;
          });
      unexamined_partial = function_boundary_policy && reached_partial_wait && !requirement &&
                           !boundary_policy_fallback;
      const bool prefetch_companion =
          cfg_has_scalar_prefetch_ && !track_translations &&
          counter_may_retire_event(counter, WaitCounterKind::X) &&
          !group.state_before.pending[counter_index(WaitCounterKind::X)].empty();
      if (!track_translations &&
          (!function_boundary_policy ||
           ((requirement || guarded_prolog_partial) && !boundary_policy_fallback)) &&
          (emitted_count != 0 || reached_partial_wait || prefetch_companion) &&
          (!requirement || requirement->witness_unknown ||
           requirement->required_count > emitted_count)) {
        const auto staged_requirement = find_staged_counter_parity_requirement(
            group, consumer, consumer_section_offset, counter, emitted_count, arch,
            function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit,
            lookahead_complete, &guarded_flat_dependency, {},
            ordered_result_counter ? StagedWait::CheckQueueAdmission : StagedWait::OmitField);
        if (!lookahead_complete) {
          if (function_boundary_policy) {
            boundary_policy_fallback = true;
          } else {
            mark_indeterminate();
            continue;
          }
        }
        if (function_boundary_policy && staged_requirement &&
            !staged_requirement->witness_unknown &&
            staged_requirement->required_count == emitted_count) {
          shared_parity_.at(key).exact = true;
          continue;
        }
        if (guarded_flat_dependency) {
          boundary_policy_fallback = true;
        }
        // A prefix with no known dependency retains the ABI policy unless
        // the staged search establishes that one count weaker is unsafe.
        if (!guarded_prolog_partial && staged_requirement &&
            CounterParityRequirement::can_improve(requirement,
                                                  staged_requirement->required_count)) {
          requirement = staged_requirement;
        }
      }
    }
    if (reached_expert_completion && requirement) {
      // The initial lookahead identifies potential uses of the original
      // events. Revisit them with the field omitted and replay later
      // instructions that independently retire those operands.
      bool complete = true;
      requirement = find_staged_counter_parity_requirement(
          group, consumer, consumer_section_offset, counter, emitted_count, arch,
          function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit, complete);
      if (!complete) {
        mark_indeterminate();
        continue;
      }
    }
    // A bounded ABI search can find a local dependency without proving
    // that this is the strongest requirement on every path.
    const bool cyclic_cfg_fixed_point_policy =
        has_loop_carried_events(counter, group.state_before, group.section_offset, arch);
    if (requirement &&
        prolog_flat_lacks_zero_witness(group, counter, emitted_count, arch, *requirement)) {
      // The first merged zero was disproved on its producer paths. Follow
      // the original events through other operands, instructions and partial
      // waits before falling back to the unknown-input ABI policy.
      bool complete = true;
      const auto other = find_staged_counter_parity_requirement(
          group, consumer, consumer_section_offset, counter, emitted_count, arch,
          kBoundaryLookaheadLimit, complete);
      if (other && !other->witness_unknown && other->required_count == emitted_count) {
        shared_parity_.at(key).exact = true;
        continue;
      }
      boundary_policy_fallback = true;
    } else if (requirement && !function_boundary_policy &&
               !refine_guarded_flat_requirement(group, consumer, consumer_section_offset, counter,
                                                emitted_count, arch, requirement)) {
      mark_indeterminate();
      continue;
    }
    if (requirement && requirement->witness_unknown) {
      if (!function_boundary_policy) {
        mark_indeterminate();
        continue;
      }
      boundary_policy_fallback = true;
    }
    // Queue admission can retire an operand at its consumer. A fence orders
    // every applicable request, even when no later register use observes it.
    if (ordered_result_counter && requirement &&
        requirement->access != WaitcheckAccessKind::MemoryOrder &&
        requirement->event.counter == counter &&
        (requirement->event.kind == WaitEventKind::Ds ||
         requirement->event.kind == WaitEventKind::VmemNoSamplerLoad)) {
      // A non-memory consumer accesses the very same pending state that an
      // adjacent wait tested. An issuing consumer may retire an older
      // result at admission, before reading even its own address operand.
      const bool immediate = requirement->consumer_section_offset == consumer_section_offset;
      bool verify = !immediate;
      if (immediate) {
        const auto events = effective_events(consumer, group.state_before.vgpr_msb, arch);
        const auto capacity = *no_wait;
        verify = std::ranges::any_of(events, [&](const ClassifiedEvent &event) {
          if (event.counter != counter) {
            return false;
          }
          const uint32_t incoming = issue_units(consumer, event, arch);
          return std::ranges::any_of(group.state_before.pending[counter_idx],
                                     [&](const PendingEvent &pending) {
                                       return pending.min_younger + incoming >= capacity;
                                     }) ||
                 std::ranges::any_of(
                     group.state_before.pending_event_ages[counter_idx].values, [&](uint8_t age) {
                       return age != kNoPendingEventAge && age + incoming >= capacity;
                     });
        });
      }
      if (verify) {
        // A prefix that matches the emitted count can also point to a
        // retired result. Replay all pending events and competing uses.
        bool complete = true;
        requirement = find_staged_counter_parity_requirement(
            group, consumer, consumer_section_offset, counter, emitted_count, arch,
            function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit, complete,
            nullptr, {}, StagedWait::CheckQueueAdmission);
        if (!complete) {
          if (function_boundary_policy) {
            boundary_policy_fallback = true;
          } else {
            mark_indeterminate();
            continue;
          }
        }
      }
    }
    const bool known_boundary_dependency =
        function_boundary_policy && (requirement.has_value() || guarded_flat_dependency);
    const bool needs_boundary_policy =
        function_boundary_policy && (boundary_policy_fallback || !requirement);
    const bool affects_source_wait =
        arch == rocjitsu::IsaFamily::Cdna5 &&
        (counter == WaitCounterKind::VmVsrc || counter == WaitCounterKind::Load ||
         counter == WaitCounterKind::Store || counter == WaitCounterKind::Ds ||
         counter == WaitCounterKind::Sample || counter == WaitCounterKind::Bvh);
    if (affects_source_wait && requirement && requirement->required_count > emitted_count &&
        !needs_boundary_policy) {
      // Positive counts can leave the same later source locked across several
      // thresholds. Keep all companions and use the zero field as the reference.
      const auto comparison = compare_vm_vsrc_uses(group, consumer, consumer_section_offset,
                                                   counter, 0, requirement->required_count, arch);
      if (comparison != SourceUseComparison::Preserved) {
        mark_indeterminate();
        continue;
      }
    }
    if (needs_boundary_policy) {
      requirement.reset();
    }
    // The fast parity path can name a conditional vector producer because
    // it reaches the wait on one CFG route, even when no active lane can
    // carry that producer through the measured field to its consumer.
    // Check only an otherwise exact attribution; the full path replay is
    // considerably more expensive than the counter dataflow pass.
    const auto needs_path = [&](const CounterParityRequirement &candidate) {
      return needs_constant_overwrite_parity_path(candidate, consumer, counter, emitted_count,
                                                  arch);
    };
    if (requirement && needs_path(*requirement)) {
      const auto has_witness = [&](CounterParityRequirement &candidate) {
        const auto lane = guarded_lane_operand(candidate.event, *candidate.consumer, candidate.reg,
                                               candidate.access, arch);
        const bool active =
            lane.has_value() || access_requires_active_lane(*candidate.consumer, candidate.reg);
        const auto pending = [&](uint32_t count, std::optional<uint32_t> encoded = {}) {
          return has_cfg_path_with_event_pending(
              candidate.event, candidate.consumer_section_offset, arch, false, active, 0,
              WaitRange{group.section_offset, group.last_wait_section_offset, count, encoded},
              lane);
        };
        // Omission shows that some drain matters. An exact threshold also
        // needs the same operand to conflict one count weaker.
        return pending(*no_wait) == true && refine_guarded_load_count(group, arch, candidate) &&
               candidate.required_count == emitted_count &&
               pending(emitted_count + 1, emitted_count) == true;
      };
      bool validated = has_witness(*requirement);
      if (!validated) {
        for (auto candidate : alternatives.values[counter_idx]) {
          if (has_witness(candidate)) {
            requirement = std::move(candidate);
            validated = true;
            break;
          }
        }
      }
      // A failed equal-count search can still miss a different operand
      // or weaker requirement. Only discard it after a complete exclusion.
      if (!validated && !function_boundary_policy &&
          excludes_load_overwrite_dependencies(group, *requirement, arch)) {
        requirement.reset();
      } else if (!validated) {
        mark_indeterminate();
        continue;
      }
    }
    const uint32_t required_count = requirement ? requirement->required_count : *no_wait;
    if (requirement && required_count == emitted_count) {
      if (emitted_count != 0) {
        if (affects_source_wait) {
          // A tighter field can discharge a younger source that is still live
          // with the emitted count, even when the first use agrees with it.
          const auto comparison = compare_vm_vsrc_uses(group, consumer, consumer_section_offset,
                                                       counter, 0, emitted_count, arch);
          if (comparison != SourceUseComparison::Preserved) {
            if (comparison == SourceUseComparison::Incomplete) {
              mark_indeterminate();
            } else if (shared) {
              shared_parity_.at(key).too_weak = true;
            }
            continue;
          }
        }
        // The first matching use rules out relaxation. Check whether the
        // encoded field leaves another original request live at a later use.
        bool complete = true;
        const auto stricter = find_staged_counter_parity_requirement(
            group, consumer, consumer_section_offset, counter, emitted_count - 1, arch,
            kParityLookaheadLimit, complete, nullptr, {}, StagedWait::ApplyField);
        if (stricter && !stricter->witness_unknown && stricter->required_count < emitted_count) {
          if (shared) {
            shared_parity_.at(key).too_weak = true;
          }
          continue;
        }
        if (!complete || (stricter && stricter->witness_unknown)) {
          mark_indeterminate();
          continue;
        }
      }
      mark_exact();
    }
    if (required_count <= emitted_count) {
      if (shared && required_count < emitted_count) {
        shared_parity_.at(key).too_weak = true;
      }
      continue;
    }

    WaitcheckCounterUnderaccountingDiagnostic diag;
    if (current_kernel_) {
      diag.has_kernel = true;
      diag.kernel_name = current_kernel_->name;
      diag.kernel_entry_offset = current_kernel_->entry_offset;
    }
    diag.counter = counter;
    diag.emitted_count = emitted_count;
    diag.required_count = required_count;
    diag.has_required_dependency = requirement.has_value();
    diag.section_name = group.section_name;
    diag.wait_section_offset = group.section_offset;
    diag.wait_file_offset = group.file_offset;
    diag.wait_instruction = group.instructions;
    diag.consumer_section_offset =
        requirement ? requirement->consumer_section_offset : consumer_section_offset;
    diag.consumer_file_offset =
        requirement ? requirement->consumer_file_offset : consumer_file_offset;
    diag.consumer_instruction =
        requirement ? requirement->consumer->disassemble() : consumer.disassemble();
    if (requirement) {
      diag.access = requirement->access;
      diag.reg = requirement->reg;
      diag.producer_section_offset = requirement->event.section_offset;
      diag.producer_file_offset = requirement->event.file_offset;
      diag.producer_instruction = requirement->event.instruction.str();
    } else {
      diag.reg = RegisterRef{RegClass::PC, 0, 1};
    }
    std::ostringstream message;
    message << "emitted " << wait_expression(counter, emitted_count, arch).value();
    if (requirement) {
      message << " is stronger than the modeled dependency requires ("
              << wait_expression(counter, required_count, arch).value() << ")";
    } else if (needs_boundary_policy) {
      message << " follows function-boundary policy";
      if (boundary_policy_fallback) {
        message << (known_boundary_dependency ? "; a dependency was found, but its strongest "
                                                "required count is unresolved"
                                              : "; the bounded dependency search was incomplete");
      }
    } else {
      message << " has no attributable modeled dependency";
    }
    message << " before " << diag.consumer_instruction;
    if (cyclic_cfg_fixed_point_policy && requirement) {
      message << " (loop-carried requests may also affect the emitted count)";
    }
    if (function_boundary_policy && requirement) {
      message << " (the function ABI may require the stronger emitted count)";
    }
    diag.message = message.str();
    if (shared) {
      auto &result = shared_parity_[key];
      if (unexamined_partial && !result.partial_policy) {
        result.partial_policy = diag;
      }
      // An incomplete context prevents advertising a weaker threshold
      // across all callers. Otherwise keep the tightest concrete witness.
      if (boundary_policy_fallback || !result.diagnostic ||
          (!result.incomplete && requirement &&
           (!result.diagnostic->has_required_dependency ||
            required_count < result.diagnostic->required_count))) {
        result.diagnostic = std::move(diag);
      }
      result.incomplete |= boundary_policy_fallback;
    } else {
      record_counter_underaccounting(std::move(diag));
    }
  }
  if (group_indeterminate) {
    ++report_.counter_parity_indeterminate_groups;
  }
}

void Analyzer::update_counter_parity_group(std::optional<PendingWaitGroup> &pending_group,
                                           const PendingState &state, const Instruction &inst,
                                           std::string_view section_name, uint64_t section_offset,
                                           uint64_t file_offset, rocjitsu::IsaFamily arch) {
  if (!options_.check_counter_parity) {
    return;
  }
  if (!pending_group && !inst.is_waitcnt() && !may_apply_embedded_wait(inst, arch)) {
    return;
  }
  if (inst.is_vskip_affected() && state.vector_skip == true) {
    return;
  }

  if (pending_group && relative_wait_operand(inst, arch)) {
    // The selector observes the state after earlier waits in this group
    // and before this instruction applies its own counter field.
    audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
    pending_group.reset();
  }
  // Count each group once, even when it ends at an unresolved block
  // boundary and never reaches audit_counter_parity_group().
  const auto start_group = [&] {
    ++report_.counter_parity_wait_groups;
    pending_group = PendingWaitGroup{state,
                                     {},
                                     section_name,
                                     section_offset,
                                     file_offset,
                                     {},
                                     is_non_entry_function_prolog(section_offset),
                                     0,
                                     current_cfg_view_index_};
  };
  const auto emitted_fields = resolved_wait_fields(state, inst, arch).value();
  if (emitted_fields) {
    const bool has_wait =
        std::ranges::any_of(*emitted_fields, [](const auto &value) { return value.has_value(); });
    if (!pending_group && has_wait) {
      start_group();
    }
    if (!pending_group) {
      return;
    }
    if (arch == rocjitsu::IsaFamily::Cdna5 &&
        (*emitted_fields)[counter_index(WaitCounterKind::Ds)] &&
        ((*emitted_fields)[counter_index(WaitCounterKind::Load)] ||
         (*emitted_fields)[counter_index(WaitCounterKind::Store)])) {
      pending_group->joint_flat_waits.push_back(*emitted_fields);
    }
    record_vm_vsrc_parity_companions(*pending_group, *emitted_fields, arch);
    pending_group->append(inst, section_offset, *emitted_fields);
    return;
  }

  if (const auto embedded_fields = embedded_wait_fields(inst, arch).value()) {
    if (!pending_group) {
      start_group();
    }
    record_vm_vsrc_parity_companions(*pending_group, *embedded_fields, arch);
    pending_group->append(inst, section_offset, *embedded_fields);
    audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
    pending_group.reset();
    return;
  }

  if (!pending_group) {
    return;
  }
  const std::string_view mnemonic = inst.mnemonic();
  const bool known_non_counter_wait = mnemonic == "s_waitcnt_depctr" || mnemonic == "s_wait_event";
  if (inst.is_waitcnt() && !known_non_counter_wait) {
    record_indeterminate_wait_group(*pending_group);
  } else {
    audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
  }
  pending_group.reset();
}

void Analyzer::finish_counter_parity_block(std::optional<PendingWaitGroup> &pending_group,
                                           rocjitsu::IsaFamily arch) {
  if (!pending_group) {
    return;
  }

  // A basic block can end at a label even when the final instruction is not
  // a control-flow instruction. In that case an emitted wait at the block
  // boundary still guards the first instruction in its sole fallthrough
  // successor. Continue the pending wait group across that structural split.
  // A block ending in a wait cannot itself branch, so multiple successors
  // remain explicitly indeterminate.
  if (current_cfg_view_index_ && *current_cfg_view_index_ < cfg_views_.size()) {
    const CfgBlockView &block = cfg_views_[*current_cfg_view_index_];
    if (block.successors.size() == 1) {
      const size_t successor_index = block.successors.front();
      if (successor_index < cfg_views_.size() &&
          !cfg_views_[successor_index].instructions.empty()) {
        const CfgInstructionView consumer = cfg_views_[successor_index].instructions.front();
        bool unresolved_overlap = false;
        if (const auto fields =
                cfg_explicit_wait_fields(successor_index, *consumer.instruction, arch)) {
          for (size_t i = 0; i < fields->size(); ++i) {
            unresolved_overlap |=
                (*fields)[i].has_value() && pending_group->emitted_counts[i].has_value();
          }
          // An adjacent repeat of an explicit full drain guards all of
          // its fields before any access. Audit the prefix up to that
          // drain and retain the successor's independent incoming paths.
          if (unresolved_overlap && !block.instructions.empty() &&
              std::ranges::all_of(*fields,
                                  [](const auto &count) { return !count || *count == 0; })) {
            const auto &last = block.instructions.back();
            const auto &wait = *last.instruction;
            if (last.section_offset + static_cast<uint64_t>(wait.size()) ==
                    consumer.section_offset &&
                wait.mnemonic() == consumer.instruction->mnemonic() &&
                !relative_wait_operand(wait, arch) &&
                explicit_wait_fields(wait, arch).value() == fields) {
              unresolved_overlap = false;
            }
          }
        }
        if ((!unresolved_overlap || relative_wait_operand(*consumer.instruction, arch)) &&
            !embedded_wait_fields(*consumer.instruction, arch).value()) {
          const size_t saved_block_index = *current_cfg_view_index_;
          current_cfg_view_index_ = successor_index;
          audit_counter_parity_group(*pending_group, *consumer.instruction, consumer.section_offset,
                                     pending_group->file_offset - pending_group->section_offset +
                                         consumer.section_offset,
                                     arch);
          current_cfg_view_index_ = saved_block_index;
          pending_group.reset();
          return;
        }
      }
    }
  }
  record_indeterminate_wait_group(*pending_group);
  pending_group.reset();
}

} // namespace rocjitsu::waitcheck_detail
