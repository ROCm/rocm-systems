// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/statistics.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace rocjitsu {

/// @brief Observations made after wave-state updates, measured in functional scheduler steps.
class ComputeStatistics {
public:
  enum class BlockedReason {
    Waitcnt,
    Barrier,
    GwsWait,
    ExportWait,
    ParamWait,
    VmRetry,
    Ending,
    MemoryTrap,
    PreLaunch,
    DebugPaused,
    RuntimePaused,
    StatusHalted,
    Sleep,
    NotReady,
    Count,
  };

  void bind(const stats::ScopeHandle &scope) {
    *this = ComputeStatistics{};
    if (!scope)
      return;
    steps_ = scope->value.counter("scheduler.steps", "steps", "Functional CU scheduler iterations",
                                  "scheduler_steps");
    active_ = scope->value.counter(
        "scheduler.active_wave_steps", "wave_steps",
        "Active waves observed after state updates, including paused waves", "scheduler_steps");
    constexpr std::array names{"waitcnt",    "barrier",      "gws_wait",       "export_wait",
                               "param_wait", "vm_retry",     "ending",         "memory_trap",
                               "pre_launch", "debug_paused", "runtime_paused", "status_halted",
                               "sleep",      "not_ready"};
    constexpr std::array descriptions{
        "Wave observations still waiting on wait counters after state updates",
        "Wave observations still waiting at a barrier after state updates",
        "Wave observations still parked on global wave synchronization after state updates",
        "Wave observations still waiting for export-buffer allocation after state updates",
        "Wave observations still waiting for pixel parameters in LDS after state updates",
        "Wave observations still waiting for unavailable memory backing after state updates",
        "Wave observations still draining memory at program end after state updates",
        "Wave observations still awaiting memory trap delivery after state updates",
        "Wave observations placed but not yet launched by their compute unit",
        "Wave observations prevented from issuing by a debugger pause",
        "Wave observations prevented from issuing by runtime suspension",
        "Wave observations prevented from issuing by architectural STATUS halt",
        "Running wave observations prevented from issuing by S_SLEEP",
        "Running wave observations prevented from issuing by modeled instruction readiness"};
    for (std::size_t index = 0; index < names.size(); ++index)
      blocked_[index] =
          scope->value.counter("scheduler." + std::string(names[index]) + "_wave_steps",
                               "wave_steps", descriptions[index], "scheduler_steps");
    observes_waves_ = static_cast<bool>(active_);
    for (const auto &counter : blocked_)
      observes_waves_ = observes_waves_ || static_cast<bool>(counter);
  }

  bool observes_waves() const noexcept { return observes_waves_; }
  /// @brief Count @p count scheduler steps.
  void step(uint64_t count = 1) const noexcept {
    if (steps_)
      steps_->value.add(count);
  }
  void active_wave() const noexcept {
    if (active_)
      active_->value.increment();
  }
  void blocked_wave(BlockedReason reason) const noexcept {
    if (const auto &counter = blocked_[static_cast<std::size_t>(reason)])
      counter->value.increment();
  }

private:
  stats::CounterHandle steps_;
  stats::CounterHandle active_;
  std::array<stats::CounterHandle, static_cast<std::size_t>(BlockedReason::Count)> blocked_{};
  bool observes_waves_ = false;
};

/// @brief Optional memory instruction lifecycle and retry queue accounting.
class MemoryPipelineStatistics {
public:
  enum class Terminal { Completed, Cancelled, Failed };

  void bind(const stats::ScopeHandle &scope, std::string_view pipeline) {
    *this = MemoryPipelineStatistics{};
    if (!scope)
      return;
    const std::string prefix = "memory." + std::string(pipeline) + ".";
    accepted_ = scope->value.counter(
        prefix + "accepted", "instructions",
        "Instructions accepted for pipeline processing, including synchronous tensor transfers");
    completed_ = scope->value.counter(prefix + "completed", "instructions",
                                      "Accepted instructions completing architectural writeback");
    cancelled_ = scope->value.counter(
        prefix + "cancelled", "instructions",
        "Accepted instructions discarded for replay, cancellation or slot reuse");
    failed_ = scope->value.counter(
        prefix + "failed", "instructions",
        "Accepted instructions rejected by a permanent access or writeback failure");
    pending_ = scope->value.sampled_value(
        prefix + "pending", "instructions",
        "Accepted instructions without a terminal outcome, including deferred writeback");
    retry_attempts_ =
        scope->value.counter(prefix + "retry_attempts", "attempts",
                             "Access attempts after an instruction entered the unavailable queue");
    unavailable_attempts_ =
        scope->value.counter(prefix + "unavailable_attempts", "attempts",
                             "Access attempts returning transient unavailability");
    retry_depth_ = scope->value.sampled_value(
        prefix + "retry_depth", "instructions",
        "Instructions retained for retry after transient unavailability");
    // Binding is permitted only before the pipeline owns any instructions.
    if (pending_)
      pending_->value.set(0);
    if (retry_depth_)
      retry_depth_->value.set(0);
    track_lifecycle_ = accepted_ || completed_ || cancelled_ || failed_ || pending_;
  }

  bool track_lifecycle() const noexcept { return track_lifecycle_; }
  void accept() const noexcept {
    if (accepted_)
      accepted_->value.increment();
    if (pending_)
      pending_->value.add(1);
  }
  void finish(Terminal terminal) const noexcept {
    const auto &counter = terminal == Terminal::Completed   ? completed_
                          : terminal == Terminal::Cancelled ? cancelled_
                                                            : failed_;
    if (counter)
      counter->value.increment();
    if (pending_)
      pending_->value.add(-1);
  }
  void retry() const noexcept {
    if (retry_attempts_)
      retry_attempts_->value.increment();
  }
  void unavailable() const noexcept {
    if (unavailable_attempts_)
      unavailable_attempts_->value.increment();
  }
  void retry_depth(std::size_t depth) const noexcept {
    if (retry_depth_)
      retry_depth_->value.set(static_cast<int64_t>(depth));
  }

private:
  stats::CounterHandle accepted_;
  stats::CounterHandle completed_;
  stats::CounterHandle cancelled_;
  stats::CounterHandle failed_;
  stats::CounterHandle retry_attempts_;
  stats::CounterHandle unavailable_attempts_;
  stats::SampledValueHandle pending_;
  stats::SampledValueHandle retry_depth_;
  bool track_lifecycle_ = false;
};

} // namespace rocjitsu
