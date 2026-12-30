// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/expert_wait_hazards.h"

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/vgpr_footprint.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <algorithm>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::amdgpu {
using waitcheck_detail::ClassifiedEvent;
using waitcheck_detail::TrackedRegisterSource;
using waitcheck_detail::WaitcheckTarget;
using waitcheck_detail::WaitEventKind;

namespace {

template <typename Span> void add_span(std::span<Span> spans, Span span) {
  auto free = std::ranges::find_if(spans, [](Span s) { return !s.count; });
  if (free != spans.end()) {
    *free = span;
    return;
  }
  // Widen the last range rather than lose an access.
  auto &last = spans.back();
  const auto first = std::min(last.first, span.first);
  const auto end = std::max(last.first + last.count, span.first + span.count);
  last = {first, static_cast<uint16_t>(end - first)};
}

template <typename Span>
std::optional<Span> first_overlap(std::span<const Span> spans, Span access) {
  for (const Span span : spans) {
    if (span.overlaps(access)) {
      const auto first = std::max(span.first, access.first);
      const auto end = std::min(span.first + span.count, access.first + access.count);
      return Span{first, static_cast<uint16_t>(end - first)};
    }
  }
  return std::nullopt;
}

uint32_t largest_wait(rocjitsu::IsaFamily arch, WaitCounterKind counter) {
  const auto no_wait = WaitCounterPolicy::counter_no_wait_value(arch, counter);
  return no_wait.succeeded() && no_wait.value() ? *no_wait.value() - 1 : 0;
}

} // namespace

bool ExpertWaitTracker::empty() const {
  return sources_.empty() &&
         std::ranges::all_of(pending_, [](const auto &queue) { return queue.empty(); });
}

void ExpertWaitTracker::clear() { *this = {}; }

uint64_t ExpertWaitTracker::ordered_after(const Ticket &ticket, Pipe pipe) const {
  const uint64_t same_pipe = issued_[pipe] - ticket.pipe_position;
  // Ordered XDL positions already belong to the XDL pipe.
  return pipe == Matrix ? same_pipe : same_pipe + (ordered_issued_ - ticket.ordered_position);
}

uint64_t ExpertWaitTracker::sources_read_after(const SourceTicket &source,
                                               std::optional<Group> writer_group) const {
  uint64_t after = 0;
  for (size_t group = 0; group < kGroups; ++group) {
    if (source.group_position[group]) {
      // A memory writer has taken its own positions, but a wait before it cannot count them.
      const bool writer = writer_group && (*writer_group == group || *writer_group == kGroups);
      after = std::max(after, group_issued_[group] - source.group_position[group] - writer);
    }
  }
  return after;
}

void ExpertWaitTracker::wait(uint32_t threshold) {
  // Within a pipe, an older VALU has at least as many positions ordered after it.
  for (size_t pipe = 0; pipe < kPipes; ++pipe) {
    auto &queue = pending_[pipe];
    while (!queue.empty() && ordered_after(queue.front(), static_cast<Pipe>(pipe)) >= threshold) {
      queue.pop_front();
    }
  }
}

void ExpertWaitTracker::wait_sources(
    const std::array<std::optional<uint32_t>, kCompletions> &completion,
    std::optional<uint32_t> vm_vsrc) {
  // Each completion counter retires its instructions in order.
  for (auto &source : sources_) {
    for (size_t counter = 0; counter < kCompletions; ++counter) {
      if (completion[counter] && source.completion_position[counter] &&
          completion_issued_[counter] - source.completion_position[counter] >=
              *completion[counter]) {
        source.completed[counter] = true;
      }
    }
  }
  std::erase_if(sources_, [&](const SourceTicket &source) {
    if (vm_vsrc && sources_read_after(source) >= *vm_vsrc) {
      return true;
    }
    bool occupied = false;
    for (size_t counter = 0; counter < kCompletions; ++counter) {
      if (source.completion_position[counter]) {
        occupied = true;
        if (!source.completed[counter]) {
          return false;
        }
      }
    }
    return occupied;
  });
}

void ExpertWaitTracker::check_sources(Span written, std::optional<Group> writer_group, uint64_t pc,
                                      void *context, Reporter report) {
  for (auto &source : sources_) {
    if (source.reported) {
      continue;
    }
    const auto hit = first_overlap<Span>(source.reads, written);
    if (!hit) {
      continue;
    }
    source.reported = true;
    const uint64_t after = sources_read_after(source, writer_group);
    report(context, {source.pc, pc,
                     RegisterRef{RegClass::VGPR, hit->first, static_cast<uint8_t>(hit->count)},
                     Access::War, Counter::VmVsrc, !writer_group, static_cast<uint32_t>(after),
                     static_cast<uint32_t>(after),
                     static_cast<uint32_t>(std::min<uint64_t>(after, max_vm_vsrc_wait_))});
  }
}

void ExpertWaitTracker::issue(const Instruction &inst, Wavefront &wf, void *context,
                              Reporter report) {
  if ((wf.wave_sched_mode_raw() & 3u) != 2u) {
    // Other modes keep the VA_VDST and VM_VSRC interlocks.
    if (!empty()) {
      clear();
    }
    return;
  }
  const auto arch = wf.cu().arch();
  if (inst.is_waitcnt()) {
    if (empty()) {
      return;
    }
    const auto fields = WaitCounterPolicy::explicit_wait_fields(inst, arch);
    if (fields.failed() || !fields.value()) {
      return;
    }
    const auto field = [&](WaitCounterKind counter) {
      return (*fields.value())[static_cast<size_t>(counter)];
    };
    if (const auto threshold = field(WaitCounterKind::VaVdst)) {
      wait(*threshold);
    }
    wait_sources(
        {field(WaitCounterKind::Ds), field(WaitCounterKind::Load), field(WaitCounterKind::Store)},
        field(WaitCounterKind::VmVsrc));
    return;
  }
  max_vm_vsrc_wait_ = largest_wait(arch, WaitCounterKind::VmVsrc);
  if (const auto kind = WaitcheckTarget::expert_valu_kind(inst, arch)) {
    if (!wf.exec()) {
      RegisterSet defs;
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        if (const auto reg = inst.dst_operand(i)->to_register_ref()) {
          defs.expand(*reg);
        }
      }
      if (!WaitcheckTarget::expert_valu_issues_without_active_lanes(inst, defs, arch,
                                                                    wf.wf_size())) {
        return;
      }
    }
    const Pipe pipe = *kind == WaitEventKind::ValuMatrix  ? Matrix
                      : *kind == WaitEventKind::ValuTrans ? Trans
                      : *kind == WaitEventKind::ValuDp    ? DoublePrecision
                                                          : Core;
    const uint32_t units = WaitcheckTarget::issue_units(
        inst, ClassifiedEvent(WaitCounterKind::VaVdst, *kind, TrackedRegisterSource::VectorDefs),
        arch);
    issued_[pipe] += units;
    total_issued_ += units;
    if (WaitcheckTarget::ordered_xdl(inst, *kind, ROCJITSU_CODE_TARGET_GFX1250, wf.wf_size())) {
      ordered_issued_ += units;
    }
    Ticket ticket{wf.pc, issued_[pipe], ordered_issued_, total_issued_};
    for_each_vgpr_access(inst, wf, [&](RegisterRef reg, bool write) {
      add_span<Span>(write ? std::span<Span>(ticket.writes) : std::span<Span>(ticket.reads),
                     {reg.index, reg.width});
    });
    for (const Span written : ticket.writes) {
      if (written.count) {
        check_sources(written, std::nullopt, wf.pc, context, report);
      }
    }
    auto &queue = pending_[pipe];
    queue.push_back(ticket);
    if (queue.size() > kHorizon) {
      queue.pop_front();
    }
    return;
  }
  // Every vector memory instruction takes a VM_VSRC position, including
  // prefetches without a completion counter.
  const auto addressing = inst.amdgpu_memory_addressing();
  const bool flat = addressing == MemoryAddressing::Flat;
  const bool lds = flat || addressing == MemoryAddressing::Lds;
  const bool vmem =
      flat || addressing == MemoryAddressing::Global || addressing == MemoryAddressing::Scratch ||
      addressing == MemoryAddressing::Buffer || addressing == MemoryAddressing::TypedBuffer ||
      addressing == MemoryAddressing::Image || addressing == MemoryAddressing::Cluster;
  if (!lds && !vmem) {
    return;
  }
  // Only the issuing thread checks a wave; reuse the classification storage.
  thread_local std::vector<ClassifiedEvent> events;
  if (WaitcheckTarget::classify_events_into(inst, arch, events, /*include_expert=*/false)
          .failed()) {
    return;
  }
  SourceTicket source{wf.pc};
  for (const auto &event : events) {
    const auto counter = event.counter == WaitCounterKind::Ds      ? std::optional{Ds}
                         : event.counter == WaitCounterKind::Load  ? std::optional{Load}
                         : event.counter == WaitCounterKind::Store ? std::optional{Store}
                                                                   : std::nullopt;
    if (!counter) {
      continue;
    }
    completion_issued_[*counter] += WaitcheckTarget::issue_units(inst, event, arch);
    source.completion_position[*counter] = completion_issued_[*counter];
  }
  // VM_VSRC counts each instruction once per group, with or without active lanes.
  for (const auto group : {Lds, Vmem}) {
    if (group == Lds ? lds : vmem) {
      source.group_position[group] = ++group_issued_[group];
    }
  }
  // A prefetch address only selects what to fetch, so an early overwrite or
  // late VALU result cannot change a value.
  if (inst.amdgpu_memory_kind() == MemoryKind::Prefetch) {
    return;
  }
  // A memory instruction without active lanes accesses no VGPRs.
  const auto *info = inst.amdgpu_memory_issue_info();
  if (!wf.exec() && (!info || info->exec_masked)) {
    return;
  }
  const std::optional<Group> group = lds && vmem ? kGroups : lds ? Lds : Vmem;
  const uint32_t max_va_wait = largest_wait(arch, WaitCounterKind::VaVdst);
  for_each_vgpr_access(inst, wf, [&](RegisterRef reg, bool write) {
    const Span access{reg.index, reg.width};
    if (!write) {
      add_span<Span>(source.reads, access);
    } else {
      check_sources(access, group, wf.pc, context, report);
    }
    for (size_t pipe = 0; pipe < kPipes; ++pipe) {
      for (auto &ticket : pending_[pipe]) {
        if (ticket.reported) {
          continue;
        }
        auto hit = first_overlap<Span>(ticket.writes, access);
        Access kind = write ? Access::Waw : Access::Raw;
        if (!hit && write) {
          hit = first_overlap<Span>(ticket.reads, access);
          kind = Access::War;
        }
        if (!hit) {
          continue;
        }
        ticket.reported = true;
        const uint64_t ordered = ordered_after(ticket, static_cast<Pipe>(pipe));
        report(context, {ticket.pc, wf.pc,
                         RegisterRef{RegClass::VGPR, hit->first, static_cast<uint8_t>(hit->count)},
                         kind, Counter::VaVdst, false,
                         static_cast<uint32_t>(total_issued_ - ticket.total_position),
                         static_cast<uint32_t>(ordered),
                         static_cast<uint32_t>(std::min<uint64_t>(ordered, max_va_wait))});
      }
    }
  });
  if (std::ranges::any_of(source.reads, [](Span span) { return span.count != 0; })) {
    sources_.push_back(source);
    if (sources_.size() > kHorizon) {
      sources_.pop_front();
    }
  }
}

} // namespace rocjitsu::amdgpu
