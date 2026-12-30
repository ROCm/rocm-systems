// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/diagnostic.h"
#include "util/intrusive_shared_ptr.h"
#include "util/log.h"
#include "util/result.h"
#include "util/statistics_metrics.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <mutex>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace stats {

/// @brief Generic collection and JSONL export options, copied when a session is created.
struct Config {
  bool enabled = false;
  /// Metric base names to collect: exact names or prefixes ending in '*'.
  /// Empty selects all metrics. A histogram or summary's base name selects
  /// its buckets and derived scalar fields together, before handle allocation.
  std::vector<std::string> include{};
  std::string directory = "stats";
  std::string format = "jsonl";
  std::string schema = "util.statistics.v1";
  std::string default_domain = "events";
};

/// @brief Shared immutable collection options, copied from the caller's config.
using ConfigHandle = util::IntrusiveSharedPtr<const util::RefCounted<Config>>;

/// @brief Append application metadata as comma-prefixed JSON object members.
/// @details Called synchronously during export while collection locks are held.
/// Writers must emit valid JSON, avoid reserved record fields, and not reenter
/// statistics objects. Scope writers are retained and must own their captures;
/// run and footer writers only need to remain valid until finish() returns.
using MetadataWriter = std::function<void(std::ostream &)>;

/// @brief Encode a string as a quoted JSON value for application metadata writers.
std::string json_string(std::string_view value);

/// @brief A component's bounded metrics. Registration is cold; update handles own their storage.
class Scope {
public:
  Scope(std::string id, std::string name, ConfigHandle config, MetadataWriter metadata = {});
  CounterHandle counter(std::string name, std::string unit, std::string description,
                        std::string domain = {});
  SampledValueHandle sampled_value(std::string name, std::string unit, std::string description,
                                   std::string domain = {});
  HistogramHandle histogram(std::string name, std::string unit, std::string description,
                            std::span<const double> bounds, std::string domain = {});
  SampleSummaryHandle sample_summary(std::string name, std::string unit, std::string description,
                                     std::string domain = {});
  const std::string &name() const { return name_; }
  void set_attribute(std::string key, std::string value);
  bool registration_failed() const { return registration_failed_.load(std::memory_order_relaxed); }
  void write_descriptors(std::ostream &output) const;
  void write_samples(std::ostream &output) const;

private:
  using MetricHandle =
      std::variant<CounterHandle, SampledValueHandle, HistogramHandle, SampleSummaryHandle>;
  static const Metric &descriptor(const MetricHandle &metric);
  bool selected(std::string_view name) const;
  // Borrowed only while mutex_ is held; no pointer into metrics_ escapes a call.
  const MetricHandle *find(std::string_view name) const;
  bool can_register(std::string_view name, bool has_summary);
  void reject_registration(std::string_view name);
  std::string id_;
  std::string name_;
  ConfigHandle config_;
  MetadataWriter metadata_;
  mutable std::mutex mutex_;
  std::vector<MetricHandle> metrics_;
  std::atomic<bool> registration_failed_{false};
  std::map<std::string, std::string> attributes_;
};

/// @brief Owns selected scopes and one final, cumulative JSONL snapshot.
/// @details Registration is cold. finish() requires all producers and metadata
/// updates to have stopped; individual atomic or locked metrics do not establish
/// a coherent multi-metric snapshot. Handles may outlive the session. Destruction
/// closes the output file without implicitly taking a snapshot.
class Session {
public:
  /// @brief Permit util's storage factory to construct only a validated session.
  class ConstructionKey {
  private:
    friend class Session;
    ConstructionKey() = default;
  };
  Session(ConstructionKey, const Config &config);
  static util::FailureOr<SessionHandle> create(const Config &config,
                                               util::DiagnosticEmitter emit_error = {});
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;
  /// @brief Reuse an opaque key's scope, or register it with an owned display name.
  /// @details The first registration defines the name and metadata for that key.
  ScopeHandle scope(std::string key, std::string name, MetadataWriter metadata = {});
  ScopeHandle find_scope(std::string_view key);
  bool selected(std::string_view metric_name) const;
  /// @brief Export once; registration failures also make the snapshot incomplete.
  void finish(bool complete, MetadataWriter run_metadata = {}, MetadataWriter footer_metadata = {});
  const std::string &output_path() const { return output_path_; }

private:
  ConfigHandle config_;
  std::string run_id_;
  std::string output_path_;
  std::FILE *output_ = nullptr;
  std::mutex mutex_;
  std::map<std::string, ScopeHandle, std::less<>> scopes_;
  bool finished_ = false;
  std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
};

inline std::string json_string(std::string_view value) {
  std::string result = "\"";
  for (unsigned char character : value) {
    if (character == '"' || character == '\\') {
      result += '\\';
      result += static_cast<char>(character);
    } else if (character < 0x20) {
      result += std::format("\\u{:04x}", character);
    } else {
      result += static_cast<char>(character);
    }
  }
  result += '"';
  return result;
}

inline void Metric::write_descriptor(std::ostream &output, std::string_view scope_id) const {
  output << std::format("{{\"record\":\"metric\",\"metric_id\":{},\"name\":{},\"unit\":{},"
                        "\"description\":{},\"domain\":{},\"kind\":{},\"value_type\":{},"
                        "\"temporality\":{}}}\n",
                        json_string(std::string(scope_id) + ":" + name_), json_string(name_),
                        json_string(unit_), json_string(description_), json_string(domain_),
                        json_string(kind_), json_string(value_type_),
                        json_string(kind_ == "gauge" ? "instantaneous" : "cumulative"));
}

inline std::string Metric::sample_prefix(std::string_view record, std::string_view scope_id,
                                         std::string_view suffix) const {
  return std::format("{{\"record\":{},\"scope_id\":{},\"metric_id\":{}", json_string(record),
                     json_string(scope_id),
                     json_string(std::string(scope_id) + ":" + name_ + std::string(suffix)));
}

inline void Metric::write_summary_descriptors(std::ostream &output,
                                              std::string_view scope_id) const {
  for (std::string_view suffix : detail::kSummaryFields) {
    const std::string name = name_ + "." + std::string(suffix);
    const std::string unit = suffix == "count"      ? "samples"
                             : suffix == "variance" ? unit_ + "^2"
                                                    : unit_;
    output << std::format("{{\"record\":\"metric\",\"metric_id\":{},\"name\":{},\"unit\":{},"
                          "\"description\":{},\"domain\":{},\"kind\":\"summary\",\"value_type\":{},"
                          "\"temporality\":\"cumulative\"}}\n",
                          json_string(std::string(scope_id) + ":" + name), json_string(name),
                          json_string(unit), json_string(description_), json_string(domain_),
                          json_string(suffix == "count" ? "u64" : "f64"));
  }
}

inline void Metric::write_summary_samples(std::ostream &output, std::string_view scope_id,
                                          const SampleSummarySnapshot &snapshot) const {
  output << sample_prefix("sample", scope_id, ".count")
         << std::format(",\"value\":\"{}\",\"overflow\":{}}}\n", snapshot.count,
                        snapshot.count_overflowed);
  const std::pair<std::string_view, double> values[] = {{".sum", snapshot.sum},
                                                        {".minimum", snapshot.minimum},
                                                        {".maximum", snapshot.maximum},
                                                        {".mean", snapshot.mean},
                                                        {".variance", snapshot.variance}};
  for (const auto &[suffix, value] : values) {
    output << sample_prefix("sample", scope_id, suffix);
    if (snapshot.invalid || snapshot.count == 0) {
      output << ",\"value\":null,\"availability\":\"unavailable\"}\n";
    } else {
      output << std::format(",\"value\":{:.17g}}}\n", value);
    }
  }
}

inline void RegisteredCounter::write_sample(std::ostream &output, std::string_view scope_id) const {
  output << sample_prefix("sample", scope_id)
         << std::format(",\"value\":\"{}\",\"overflow\":{}}}\n", value(), overflowed());
}

inline void RegisteredSampledValue::write_sample(std::ostream &output,
                                                 std::string_view scope_id) const {
  output << sample_prefix("sample", scope_id);
  if (!available()) {
    output << ",\"value\":null,\"availability\":\"unavailable\"}\n";
    return;
  }
  output << std::format(",\"value\":\"{}\",\"overflow\":{}}}\n", value(),
                        overflowed_.load(std::memory_order_relaxed));
}

inline void RegisteredHistogram::write_descriptor(std::ostream &output,
                                                  std::string_view scope_id) const {
  Metric::write_descriptor(output, scope_id);
  write_summary_descriptors(output, scope_id);
}

inline void RegisteredHistogram::write_sample(std::ostream &output,
                                              std::string_view scope_id) const {
  std::lock_guard lock(mutex_);
  const HistogramSnapshot snapshot = histogram_.snapshot();
  for (size_t index = 0; index < snapshot.counts.size(); ++index) {
    output << sample_prefix("histogram_bucket", scope_id)
           << std::format(",\"bucket_index\":{},\"upper_bound\":{},\"count\":\"{}\","
                          "\"overflow\":{}}}\n",
                          index,
                          index < snapshot.upper_bounds.size()
                              ? std::format("{:.17g}", snapshot.upper_bounds[index])
                              : "null",
                          snapshot.counts[index], snapshot.overflowed);
  }
  write_summary_samples(output, scope_id, snapshot.summary);
}

inline void RegisteredSampleSummary::write_descriptor(std::ostream &output,
                                                      std::string_view scope_id) const {
  write_summary_descriptors(output, scope_id);
}

inline void RegisteredSampleSummary::write_sample(std::ostream &output,
                                                  std::string_view scope_id) const {
  std::lock_guard lock(mutex_);
  write_summary_samples(output, scope_id, summary_.snapshot());
}

inline Scope::Scope(std::string id, std::string name, ConfigHandle config, MetadataWriter metadata)
    : id_(std::move(id)), name_(std::move(name)), config_(std::move(config)),
      metadata_(std::move(metadata)) {}

namespace detail {

inline bool metric_selected(const Config &config, std::string_view name) {
  if (!config.enabled) {
    return false;
  }
  if (config.include.empty()) {
    return true;
  }
  for (const std::string &pattern : config.include) {
    if (pattern == name ||
        (pattern.ends_with('*') &&
         name.starts_with(std::string_view(pattern).substr(0, pattern.size() - 1)))) {
      return true;
    }
  }
  return false;
}

} // namespace detail

inline bool Scope::selected(std::string_view name) const {
  return detail::metric_selected(config_->value, name);
}

inline bool Session::selected(std::string_view metric_name) const {
  return detail::metric_selected(config_->value, metric_name);
}

inline const Metric &Scope::descriptor(const MetricHandle &metric) {
  return std::visit([](const auto &handle) -> const Metric & { return handle->value; }, metric);
}

inline const Scope::MetricHandle *Scope::find(std::string_view name) const {
  for (const MetricHandle &metric : metrics_) {
    if (descriptor(metric).name() == name) {
      return &metric;
    }
  }
  return nullptr;
}

inline bool Scope::can_register(std::string_view name, bool has_summary) {
  for (const MetricHandle &metric : metrics_) {
    if (descriptor(metric).reserves_name(name)) {
      reject_registration(name);
      return false;
    }
    if (has_summary) {
      for (std::string_view suffix : detail::kSummaryFields) {
        if (descriptor(metric).reserves_name(std::string(name) + "." + std::string(suffix))) {
          reject_registration(name);
          return false;
        }
      }
    }
  }
  return true;
}

inline void Scope::reject_registration(std::string_view name) {
  registration_failed_.store(true, std::memory_order_relaxed);
  util::Logger::warn("conflicting statistics registration for '", name, "' in '", name_, "'");
}

inline CounterHandle Scope::counter(std::string name, std::string unit, std::string description,
                                    std::string domain) {
  if (!selected(name)) {
    return {};
  }
  if (domain.empty()) {
    domain = config_->value.default_domain;
  }
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<CounterHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "counter", "u64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, false)) {
    return {};
  }
  auto result = CounterHandle::make(std::move(name), std::move(unit), std::move(description),
                                    std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline SampledValueHandle Scope::sampled_value(std::string name, std::string unit,
                                               std::string description, std::string domain) {
  if (!selected(name)) {
    return {};
  }
  if (domain.empty()) {
    domain = config_->value.default_domain;
  }
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<SampledValueHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "gauge", "i64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, false)) {
    return {};
  }
  auto result = SampledValueHandle::make(std::move(name), std::move(unit), std::move(description),
                                         std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline HistogramHandle Scope::histogram(std::string name, std::string unit, std::string description,
                                        std::span<const double> bounds, std::string domain) {
  if (!selected(name)) {
    return {};
  }
  if (domain.empty()) {
    domain = config_->value.default_domain;
  }
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *histogram = std::get_if<HistogramHandle>(existing);
    if (!histogram || !(*histogram)->value.matches(unit, description, domain, "histogram", "f64") ||
        !(*histogram)->value.matches_bounds(bounds)) {
      reject_registration(name);
      return {};
    }
    return *histogram;
  }
  if (!can_register(name, true)) {
    return {};
  }
  util::StringDiagnostic diagnostic;
  util::FailureOr<Histogram> histogram = Histogram::create(bounds, diagnostic.emitter());
  if (histogram.failed()) {
    registration_failed_.store(true, std::memory_order_relaxed);
    util::Logger::warn("cannot register statistics histogram: ", diagnostic.message());
    return {};
  }
  auto result = HistogramHandle::make(std::move(name), std::move(unit), std::move(description),
                                      std::move(domain), std::move(histogram).value());
  metrics_.push_back(result);
  return result;
}

inline void Scope::write_descriptors(std::ostream &output) const {
  std::lock_guard lock(mutex_);
  output << std::format("{{\"record\":\"scope\",\"scope_id\":{},\"name\":{}", json_string(id_),
                        json_string(name_));
  if (metadata_) {
    metadata_(output);
  }
  output << ",\"attributes\":{";
  bool first = true;
  for (const auto &[key, value] : attributes_) {
    if (!first) {
      output << ',';
    }
    first = false;
    output << json_string(key) << ':' << json_string(value);
  }
  output << "}}\n";
  for (const MetricHandle &metric : metrics_) {
    std::visit([&](const auto &handle) { handle->value.write_descriptor(output, id_); }, metric);
  }
}

inline void Scope::set_attribute(std::string key, std::string value) {
  std::lock_guard lock(mutex_);
  attributes_.insert_or_assign(std::move(key), std::move(value));
}

inline SampleSummaryHandle Scope::sample_summary(std::string name, std::string unit,
                                                 std::string description, std::string domain) {
  if (!selected(name)) {
    return {};
  }
  if (domain.empty()) {
    domain = config_->value.default_domain;
  }
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<SampleSummaryHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "summary", "f64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, true)) {
    return {};
  }
  auto result = SampleSummaryHandle::make(std::move(name), std::move(unit), std::move(description),
                                          std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline void Scope::write_samples(std::ostream &output) const {
  std::lock_guard lock(mutex_);
  for (const MetricHandle &metric : metrics_) {
    std::visit([&](const auto &handle) { handle->value.write_sample(output, id_); }, metric);
  }
}

inline Session::Session(ConstructionKey, const Config &config)
    : config_(ConfigHandle::make(config)) {}

inline util::FailureOr<SessionHandle> Session::create(const Config &config,
                                                      util::DiagnosticEmitter emit_error) {
  if (!config.enabled) {
    return SessionHandle{};
  }
  if (config.format != "jsonl" || config.directory.empty() || config.schema.empty()) {
    return emit_error.emit()
           << "statistics requires jsonl output and a nonempty directory and schema";
  }
  for (const std::string &pattern : config.include) {
    const size_t wildcard = pattern.find('*');
    if (pattern.empty() || (wildcard != std::string::npos && wildcard != pattern.size() - 1)) {
      return emit_error.emit() << "statistics.include accepts metric names or trailing-* prefixes";
    }
  }
  std::error_code error;
  std::filesystem::create_directories(config.directory, error);
  if (error) {
    return emit_error.emit() << "cannot create statistics directory: " << error.message();
  }
  auto session = SessionHandle::make(ConstructionKey{}, config);
  static std::atomic<uint64_t> sequence{0};
  const auto timestamp = std::chrono::system_clock::now().time_since_epoch().count();
  for (unsigned attempt = 0; attempt != 16; ++attempt) {
    session->value.run_id_ = std::format("{}-{}", timestamp, sequence.fetch_add(1));
    session->value.output_path_ =
        (std::filesystem::path(config.directory) / (session->value.run_id_ + ".jsonl")).string();
    session->value.output_ = std::fopen(session->value.output_path_.c_str(), "wx");
    if (session->value.output_) {
      return session;
    }
    if (errno != EEXIST) {
      break;
    }
  }
  return emit_error.emit() << "cannot open statistics output: " << std::strerror(errno);
}

inline Session::~Session() {
  if (output_) {
    std::fclose(output_);
  }
}

inline ScopeHandle Session::scope(std::string key, std::string name, MetadataWriter metadata) {
  std::lock_guard lock(mutex_);
  if (finished_) {
    return {};
  }
  if (const auto existing = scopes_.find(key); existing != scopes_.end()) {
    return existing->second;
  }
  auto result = ScopeHandle::make(std::to_string(scopes_.size()), std::move(name), config_,
                                  std::move(metadata));
  scopes_.emplace(std::move(key), result);
  return result;
}

inline ScopeHandle Session::find_scope(std::string_view key) {
  std::lock_guard lock(mutex_);
  if (finished_) {
    return {};
  }
  const auto scope = scopes_.find(key);
  return scope == scopes_.end() ? nullptr : scope->second;
}

inline void Session::finish(bool complete, MetadataWriter run_metadata,
                            MetadataWriter footer_metadata) {
  std::lock_guard lock(mutex_);
  if (finished_) {
    return;
  }
  finished_ = true;
  for (const auto &[key, scope] : scopes_) {
    if (scope->value.registration_failed()) {
      complete = false;
    }
  }
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin_).count();
  std::ostringstream output;
  output << std::format("{{\"schema\":{},\"record\":\"run\",\"run_id\":{},"
                        "\"host_seconds\":{:.17g}",
                        json_string(config_->value.schema), json_string(run_id_), elapsed);
  if (run_metadata) {
    run_metadata(output);
  }
  output << "}\n";
  for (const auto &[key, scope] : scopes_) {
    scope->value.write_descriptors(output);
  }
  output << std::format(
      "{{\"record\":\"snapshot_begin\",\"snapshot_id\":\"1\",\"epoch\":\"0\",\"complete\":{}}}\n",
      complete);
  for (const auto &[key, scope] : scopes_) {
    scope->value.write_samples(output);
  }
  output << "{\"record\":\"snapshot_end\",\"snapshot_id\":\"1\",\"epoch\":\"0\"}\n";
  output << std::format("{{\"record\":\"session_end\",\"complete\":{}", complete);
  if (footer_metadata) {
    footer_metadata(output);
  }
  output << "}\n";
  const std::string contents = std::move(output).str();
  if (std::fwrite(contents.data(), 1, contents.size(), output_) != contents.size() ||
      std::fflush(output_) != 0) {
    util::Logger::warn("cannot write statistics output '", output_path_,
                       "': ", std::strerror(errno));
  }
}

} // namespace stats
