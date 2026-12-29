// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/statistics_metrics.h"

#include <array>
#include <cstddef>
#include <cstdint>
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

  void bind(const stats::ScopeHandle &scope);

  bool observes_waves() const noexcept { return observes_waves_; }
  /// @brief Count @p count scheduler steps.
  void step(uint64_t count = 1) const noexcept {
    if (steps_) {
      steps_->value.add(count);
    }
  }
  void active_wave() const noexcept {
    if (active_) {
      active_->value.increment();
    }
  }
  void blocked_wave(BlockedReason reason) const noexcept {
    if (const auto &counter = blocked_[static_cast<std::size_t>(reason)]) {
      counter->value.increment();
    }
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

  void bind(const stats::ScopeHandle &scope, std::string_view pipeline);

  bool track_lifecycle() const noexcept { return track_lifecycle_; }
  void accept() const noexcept {
    if (accepted_) {
      accepted_->value.increment();
    }
    if (pending_) {
      pending_->value.add(1);
    }
  }
  void finish(Terminal terminal) const noexcept {
    const auto &counter = terminal == Terminal::Completed   ? completed_
                          : terminal == Terminal::Cancelled ? cancelled_
                                                            : failed_;
    if (counter) {
      counter->value.increment();
    }
    if (pending_) {
      pending_->value.add(-1);
    }
  }
  void retry() const noexcept {
    if (retry_attempts_) {
      retry_attempts_->value.increment();
    }
  }
  void unavailable() const noexcept {
    if (unavailable_attempts_) {
      unavailable_attempts_->value.increment();
    }
  }
  void retry_depth(std::size_t depth) const noexcept {
    if (retry_depth_) {
      retry_depth_->value.set(static_cast<int64_t>(depth));
    }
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
