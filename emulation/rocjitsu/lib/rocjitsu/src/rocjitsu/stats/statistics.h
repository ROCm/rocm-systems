// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/diagnostic.h"
#include "util/statistics.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <map>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu {

class StatisticsSession;
using StatisticsSessionHandle = util::IntrusiveSharedPtr<util::RefCounted<StatisticsSession>>;

/// @brief Select component aggregates or per-dispatch detail independently of scope names.
enum class StatisticsScopeKind { Component, Dispatch };

struct StatisticsConfig {
  bool enabled = false;
  std::vector<std::string> include{};
  std::vector<StatisticsScopeKind> scopes = {StatisticsScopeKind::Component,
                                             StatisticsScopeKind::Dispatch};
  std::string directory = "stats";
  std::string format = "jsonl";
  uint32_t max_dispatch_scopes = 1024;
};

/// @brief One reset observation; destruction records failure unless complete() was called.
/// @details Moving transfers outcome ownership. The metadata storage outlives the session
/// if a reset is still held, but finish() requires every observation to have ended.
class StatisticsReset {
public:
  enum class Kind { FunctionLevel, Bus, LostConnection, Mode2, Count };
  StatisticsReset() = default;
  ~StatisticsReset();
  StatisticsReset(const StatisticsReset &) = delete;
  StatisticsReset &operator=(const StatisticsReset &) = delete;
  StatisticsReset(StatisticsReset &&) noexcept = default;
  StatisticsReset &operator=(StatisticsReset &&) = delete;
  void complete() noexcept { completed_ = true; }

private:
  friend class StatisticsSession;
  struct Counts {
    stats::Counter attempts;
    stats::Counter completed;
    stats::Counter failed;
  };
  struct State {
    std::mutex mutex;
    std::array<Counts, static_cast<std::size_t>(Kind::Count)> kinds;
    uint64_t active = 0;
  };
  using StateHandle = util::IntrusiveSharedPtr<util::RefCounted<State>>;
  StatisticsReset(StateHandle state, Kind kind);
  StateHandle state_;
  Kind kind_ = Kind::FunctionLevel;
  bool completed_ = false;
};

/// @brief VM policy and provenance around the reusable util statistics collection.
/// @details finish() requires all core, frontend and plugin producers stopped.
class StatisticsSession {
public:
  /// @brief Restrict storage construction to create() after option validation.
  class ConstructionKey {
  private:
    friend class StatisticsSession;
    ConstructionKey() = default;
  };
  StatisticsSession(ConstructionKey, const StatisticsConfig &config, std::string node,
                    std::string execution_model, stats::SessionHandle collection);
  static util::FailureOr<StatisticsSessionHandle> create(const StatisticsConfig &config,
                                                         std::string node,
                                                         std::string execution_model,
                                                         util::DiagnosticEmitter emit_error = {});
  StatisticsSession(const StatisticsSession &) = delete;
  StatisticsSession &operator=(const StatisticsSession &) = delete;
  stats::ScopeHandle scope(std::string path, uint32_t gpu_id,
                           StatisticsScopeKind kind = StatisticsScopeKind::Component);
  /// @brief Register a GPU's reset metadata independently of metric and scope filters.
  void register_gpu(uint32_t gpu_id);
  /// @brief Observe a registered GPU's reset without clearing or rebinding any metrics.
  /// @details Begin before quiescing and call complete() only after reset returns to service.
  [[nodiscard]] StatisticsReset observe_reset(uint32_t gpu_id, StatisticsReset::Kind kind);
  void mark_incomplete() noexcept { incomplete_.store(true, std::memory_order_relaxed); }
  void mark_run_complete() noexcept { ran_.store(true, std::memory_order_relaxed); }
  void finish();
  const std::string &output_path() const { return collection_->value.output_path(); }
  bool selected(std::string_view metric_name) const {
    return collection_->value.selected(metric_name);
  }

private:
  void write_gpu_metadata(std::ostream &output) const;
  void write_run_metadata(std::ostream &output) const;
  StatisticsConfig config_;
  std::string node_;
  std::string execution_model_;
  stats::SessionHandle collection_;
  std::mutex mutex_;
  std::map<uint32_t, StatisticsReset::StateHandle> gpu_resets_;
  uint32_t dispatch_scopes_ = 0;
  stats::Counter dropped_dispatch_scopes_;
  std::atomic<bool> incomplete_{false};
  std::atomic<bool> ran_{false};
  bool finished_ = false;
};

} // namespace rocjitsu
