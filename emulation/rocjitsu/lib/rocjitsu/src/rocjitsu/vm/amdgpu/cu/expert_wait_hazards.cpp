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

namespace rocjitsu::amdgpu {
using waitcheck_detail::ClassifiedEvent;
using waitcheck_detail::TrackedRegisterSource;
using waitcheck_detail::WaitcheckTarget;
using waitcheck_detail::WaitEventKind;

bool ExpertWaitTracker::empty() const {
  return std::ranges::all_of(pending_, [](const auto &queue) { return queue.empty(); });
}

void ExpertWaitTracker::clear() { *this = {}; }

uint64_t ExpertWaitTracker::ordered_after(const Ticket &ticket, Pipe pipe) const {
  const uint64_t same_pipe = issued_[pipe] - ticket.pipe_position;
  // Ordered XDL positions already belong to the XDL pipe.
  return pipe == Matrix ? same_pipe : same_pipe + (ordered_issued_ - ticket.ordered_position);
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

void ExpertWaitTracker::issue(const Instruction &inst, Wavefront &wf, void *context,
                              Reporter report) {
  if ((wf.wave_sched_mode_raw() & 3u) != 2u) {
    // Other modes keep the VA_VDST interlock.
    if (!empty()) {
      clear();
    }
    return;
  }
  const auto arch = wf.cu().arch();
  if (inst.is_waitcnt()) {
    if (!empty()) {
      const auto fields = WaitCounterPolicy::explicit_wait_fields(inst, arch);
      if (fields.succeeded() && fields.value()) {
        if (const auto threshold =
                (*fields.value())[static_cast<size_t>(WaitCounterKind::VaVdst)]) {
          wait(*threshold);
        }
      }
    }
    return;
  }
  if (const auto kind = WaitcheckTarget::expert_valu_kind(inst, arch)) {
    RegisterSet defs;
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      if (const auto reg = inst.dst_operand(i)->to_register_ref()) {
        defs.expand(*reg);
      }
    }
    if (!wf.exec() &&
        !WaitcheckTarget::expert_valu_issues_without_active_lanes(inst, defs, arch, wf.wf_size())) {
      return;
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
      const auto spans = write ? std::span<Span>(ticket.writes) : std::span<Span>(ticket.reads);
      const Span span{reg.index, reg.width};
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
    });
    auto &queue = pending_[pipe];
    queue.push_back(ticket);
    if (queue.size() > kHorizon) {
      queue.pop_front();
    }
    return;
  }
  if (!inst.is_memory_op() || empty()) {
    return;
  }
  // A memory instruction without active lanes accesses no VGPRs.
  const auto *info = inst.amdgpu_memory_issue_info();
  if (!wf.exec() && (!info || info->exec_masked)) {
    return;
  }
  const auto no_wait = WaitCounterPolicy::counter_no_wait_value(arch, WaitCounterKind::VaVdst);
  const uint32_t max_wait =
      no_wait.succeeded() && no_wait.value() ? *no_wait.value() - 1 : uint32_t{0};
  for_each_vgpr_access(inst, wf, [&](RegisterRef reg, bool write) {
    const Span access{reg.index, reg.width};
    for (size_t pipe = 0; pipe < kPipes; ++pipe) {
      for (auto &ticket : pending_[pipe]) {
        if (ticket.reported) {
          continue;
        }
        const auto conflict = [&](std::span<const Span> spans) -> std::optional<Span> {
          for (const Span span : spans) {
            if (span.overlaps(access)) {
              const auto first = std::max(span.first, access.first);
              const auto end = std::min(span.first + span.count, access.first + access.count);
              return Span{first, static_cast<uint16_t>(end - first)};
            }
          }
          return std::nullopt;
        };
        auto hit = conflict(ticket.writes);
        Access kind = write ? Access::Waw : Access::Raw;
        if (!hit && write) {
          hit = conflict(ticket.reads);
          kind = Access::War;
        }
        if (!hit) {
          continue;
        }
        ticket.reported = true;
        const uint64_t ordered = ordered_after(ticket, static_cast<Pipe>(pipe));
        report(context, {ticket.pc, wf.pc,
                         RegisterRef{RegClass::VGPR, hit->first, static_cast<uint8_t>(hit->count)},
                         kind, static_cast<uint32_t>(total_issued_ - ticket.total_position),
                         static_cast<uint32_t>(ordered),
                         static_cast<uint32_t>(std::min<uint64_t>(ordered, max_wait))});
      }
    }
  });
}

} // namespace rocjitsu::amdgpu
