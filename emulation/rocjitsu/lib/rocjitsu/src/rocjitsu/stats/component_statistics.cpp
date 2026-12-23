// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/stats/cache_statistics.h"
#include "rocjitsu/stats/compute_statistics.h"
#include "util/statistics.h"

#include <array>
#include <string>

namespace rocjitsu {

void CacheStatistics::bind(const stats::ScopeHandle &scope) {
  *this = CacheStatistics{};
  if (!scope) {
    return;
  }
  requests_ = scope->value.counter("cache.read_requests", "requests",
                                   "Nonempty incoming read spans attempted, including retries");
  bytes_ =
      scope->value.counter("cache.read_bytes", "bytes", "Bytes in attempted incoming read spans");
  hits_ = scope->value.counter("cache.read_hit_chunks", "chunks",
                               "Demand chunks served by resident bytes");
  misses_ = scope->value.counter(
      "cache.read_miss_chunks", "chunks",
      "Demand lookups without usable resident bytes, including retried misses");
  bypasses_ =
      scope->value.counter("cache.read_bypass_chunks", "chunks",
                           "Demand chunks bypassing cache lookup or forcing coherent refetch");
  unavailable_probes_ = scope->value.counter("cache.peer_probe_unavailable", "requests",
                                             "Peer probes refused before resident-byte lookup");
  constexpr std::array bounds{1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024., 4096.};
  sizes_ = scope->value.histogram("cache.read_size", "bytes", "Attempted incoming read span sizes",
                                  bounds);
  observe_requests_ = requests_ || bytes_ || sizes_;
}

void ComputeStatistics::bind(const stats::ScopeHandle &scope) {
  *this = ComputeStatistics{};
  if (!scope) {
    return;
  }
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
  for (std::size_t index = 0; index < names.size(); ++index) {
    blocked_[index] = scope->value.counter("scheduler." + std::string(names[index]) + "_wave_steps",
                                           "wave_steps", descriptions[index], "scheduler_steps");
  }
  observes_waves_ = static_cast<bool>(active_);
  for (const auto &counter : blocked_) {
    observes_waves_ = observes_waves_ || static_cast<bool>(counter);
  }
}

void MemoryPipelineStatistics::bind(const stats::ScopeHandle &scope, std::string_view pipeline) {
  *this = MemoryPipelineStatistics{};
  if (!scope) {
    return;
  }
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
  retry_depth_ =
      scope->value.sampled_value(prefix + "retry_depth", "instructions",
                                 "Instructions retained for retry after transient unavailability");
  // Binding is permitted only before the pipeline owns any instructions.
  if (pending_) {
    pending_->value.set(0);
  }
  if (retry_depth_) {
    retry_depth_->value.set(0);
  }
  track_lifecycle_ = accepted_ || completed_ || cancelled_ || failed_ || pending_;
}

} // namespace rocjitsu
