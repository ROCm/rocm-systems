// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/diagnostic.h"
#include "util/intrusive_shared_ptr.h"
#include "util/log.h"
#include "util/result.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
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

struct [[nodiscard]] CounterSnapshot {
  uint64_t value = 0;
  bool overflowed = false;
};

/// @brief A monotonic counter with saturating, explicitly reported overflow.
/// @details Statistics primitives require one owner or external synchronization,
/// including for snapshots. They do not create a publication or sampling barrier.
class [[nodiscard]] Counter {
public:
  constexpr void increment() noexcept { add(1); }
  constexpr void add(uint64_t amount) noexcept {
    const uint64_t previous = value_;
    value_ += amount;
    if (value_ < previous) {
      value_ = std::numeric_limits<uint64_t>::max();
      overflowed_ = true;
    }
  }

  /// @brief Add another counter's observations, including its overflow state.
  constexpr void merge(const Counter &other) noexcept {
    add(other.value_);
    overflowed_ |= other.overflowed_;
  }

  [[nodiscard]] constexpr uint64_t value() const noexcept { return value_; }
  [[nodiscard]] constexpr bool overflowed() const noexcept { return overflowed_; }
  constexpr CounterSnapshot snapshot() const noexcept {
    return {.value = value_, .overflowed = overflowed_};
  }

private:
  uint64_t value_ = 0;
  bool overflowed_ = false;
};

struct [[nodiscard]] SampledValueSnapshot {
  int64_t value = 0;
  bool available = false;
};

/// @brief The latest observed signed value, such as a queue's current depth.
/// @details set() replaces the previous observation rather than accumulating it.
/// An unset value is unavailable, which is distinct from observing an empty queue
/// with set(0). There is no implicit merge: combining independent current values
/// requires the caller to choose a meaningful reduction for the measured quantity.
class [[nodiscard]] SampledValue {
public:
  constexpr void set(int64_t value) noexcept {
    value_ = value;
    available_ = true;
  }

  [[nodiscard]] constexpr int64_t value() const noexcept { return value_; }
  [[nodiscard]] constexpr bool available() const noexcept { return available_; }
  constexpr SampledValueSnapshot snapshot() const noexcept {
    return {.value = value_, .available = available_};
  }

private:
  int64_t value_ = 0;
  bool available_ = false;
};

struct [[nodiscard]] SampleSummarySnapshot {
  uint64_t count = 0;
  double sum = 0;
  double minimum = 0;
  double maximum = 0;
  double mean = 0;
  double variance = 0;
  bool count_overflowed = false;
  bool invalid = false;
};

/// @brief Count, sum, extrema, mean, and population variance of recorded samples.
/// @details Uses Welford's online algorithm; merge() combines sample populations.
/// An empty summary has count zero; its numeric fields are placeholders.
/// Nonfinite input is rejected. Overflow or rejected input makes invalid sticky;
/// consumers must then treat its numeric aggregates as unavailable. Count retains
/// the number of finite observations, saturating on overflow and setting
/// count_overflowed independently of invalid floating-point aggregates. Updates
/// allocate no storage, and snapshots never expose a nonfinite floating-point value.
class [[nodiscard]] SampleSummary {
public:
  void record(double value) noexcept {
    if (!std::isfinite(value)) {
      invalid_ = true;
      return;
    }
    if (count_.value() == std::numeric_limits<uint64_t>::max()) {
      count_.increment();
      invalid_ = true;
      return;
    }
    count_.increment();
    if (count_.value() == 1) {
      sum_ = minimum_ = maximum_ = mean_ = value;
      return;
    }
    minimum_ = std::min(minimum_, value);
    maximum_ = std::max(maximum_, value);
    const double delta = value - mean_;
    const double mean = mean_ + delta / static_cast<double>(count_.value());
    const double squared_deviations = squared_deviations_ + delta * (value - mean);
    const double sum = sum_ + value;
    if (!std::isfinite(sum) || !std::isfinite(mean) || !std::isfinite(squared_deviations)) {
      invalid_ = true;
      return;
    }
    sum_ = sum;
    mean_ = mean;
    squared_deviations_ = squared_deviations;
  }

  /// @brief Combine the moments of two populations without retaining their samples.
  void merge(const SampleSummary &other) noexcept {
    const bool invalid = invalid_ || other.invalid_;
    if (other.count_.value() == 0) {
      invalid_ = invalid;
      return;
    }
    if (count_.value() == 0) {
      *this = other;
      invalid_ = invalid;
      return;
    }
    const uint64_t left_count = count_.value();
    const uint64_t right_count = other.count_.value();
    const double delta = other.mean_ - mean_;
    const double total_count = static_cast<double>(left_count) + static_cast<double>(right_count);
    const double mean = mean_ + delta * (static_cast<double>(right_count) / total_count);
    // Weight one factor before multiplying to avoid an unnecessary overflow of delta squared.
    const double squared_deviations =
        squared_deviations_ + other.squared_deviations_ +
        delta * (delta * (static_cast<double>(left_count) / total_count)) *
            static_cast<double>(right_count);
    const double sum = sum_ + other.sum_;
    const double minimum = std::min(minimum_, other.minimum_);
    const double maximum = std::max(maximum_, other.maximum_);
    count_.merge(other.count_);
    invalid_ = invalid || count_.overflowed();
    minimum_ = minimum;
    maximum_ = maximum;
    if (!std::isfinite(sum) || !std::isfinite(mean) || !std::isfinite(squared_deviations)) {
      invalid_ = true;
      return;
    }
    sum_ = sum;
    mean_ = mean;
    squared_deviations_ = squared_deviations;
  }

  [[nodiscard]] uint64_t count() const noexcept { return count_.value(); }
  [[nodiscard]] double sum() const noexcept { return sum_; }
  [[nodiscard]] bool invalid() const noexcept { return invalid_; }
  SampleSummarySnapshot snapshot() const noexcept {
    return {.count = count_.value(),
            .sum = sum_,
            .minimum = minimum_,
            .maximum = maximum_,
            .mean = mean_,
            .variance =
                count_.value() == 0
                    ? 0
                    : std::max(0.0, squared_deviations_ / static_cast<double>(count_.value())),
            .count_overflowed = count_.overflowed(),
            .invalid = invalid_};
  }

private:
  Counter count_;
  double sum_ = 0;
  double minimum_ = 0;
  double maximum_ = 0;
  double mean_ = 0;
  double squared_deviations_ = 0;
  bool invalid_ = false;
};

struct [[nodiscard]] HistogramSnapshot {
  std::vector<double> upper_bounds;
  std::vector<uint64_t> counts;
  SampleSummarySnapshot summary;
  bool overflowed = false;
};

/// @brief A fixed-layout histogram with inclusive upper bounds and an unbounded final bucket.
/// @details Each bucket counts samples in its own interval over the accumulator
/// lifetime. The first bucket includes all values up to its bound; each later
/// bucket excludes the previous bound. The final, unbounded bucket counts values
/// above the last bound. Snapshot overflowed means at least one bucket counter
/// exceeded UINT64_MAX and saturated. Setup, rejected-merge diagnostics, and owned
/// snapshots can allocate; recording and successful merges cannot.
class [[nodiscard]] Histogram {
public:
  static util::FailureOr<Histogram> create(std::span<const double> upper_bounds,
                                           util::DiagnosticEmitter emit_error = {}) {
    for (size_t index = 0; index < upper_bounds.size(); ++index) {
      if (!std::isfinite(upper_bounds[index]) ||
          (index != 0 && upper_bounds[index - 1] >= upper_bounds[index]))
        return emit_error.emit() << "histogram bounds must be finite and strictly increasing";
    }
    return Histogram(upper_bounds);
  }

  void record(double value) noexcept {
    summary_.record(value);
    if (!std::isfinite(value))
      return;
    const size_t bucket =
        static_cast<size_t>(std::lower_bound(upper_bounds_.begin(), upper_bounds_.end(), value) -
                            upper_bounds_.begin());
    counts_[bucket].increment();
  }

  /// @brief Add counts and sample moments from a histogram with identical bounds.
  util::Result merge(const Histogram &other, util::DiagnosticEmitter emit_error = {}) {
    if (upper_bounds_ != other.upper_bounds_)
      return emit_error.emit() << "cannot merge histograms with different bounds";
    for (size_t bucket = 0; bucket < counts_.size(); ++bucket)
      counts_[bucket].merge(other.counts_[bucket]);
    summary_.merge(other.summary_);
    return util::Result::success();
  }

  HistogramSnapshot snapshot() const {
    HistogramSnapshot result;
    result.upper_bounds = upper_bounds_;
    result.counts.reserve(counts_.size());
    for (const Counter &counter : counts_) {
      result.counts.push_back(counter.value());
      result.overflowed |= counter.overflowed();
    }
    result.summary = summary_.snapshot();
    return result;
  }

private:
  explicit Histogram(std::span<const double> upper_bounds)
      : upper_bounds_(upper_bounds.begin(), upper_bounds.end()), counts_(upper_bounds.size() + 1) {}

  std::vector<double> upper_bounds_;
  std::vector<Counter> counts_;
  SampleSummary summary_;
};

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

/// @brief A named measured quantity registered within a scope, such as cache hit count.
/// @details Its descriptor identifies the unit, measurement domain, kind (counter,
/// gauge, summary, or histogram), and value type used to interpret its samples.
/// Producers update observations through typed handles. The registry and those
/// handles share ownership of concrete metric storage. Scope keeps a variant of
/// those handle types; this common base supplies metadata and JSON encoding only.
class Metric {
public:
  const std::string &name() const { return name_; }
  bool matches(std::string_view unit, std::string_view description, std::string_view domain,
               std::string_view kind, std::string_view value_type) const;
  bool reserves_name(std::string_view name) const;
  void write_descriptor(std::ostream &output, std::string_view scope_id) const;

protected:
  Metric(std::string name, std::string unit, std::string description, std::string domain,
         std::string kind, std::string value_type);
  ~Metric() = default;
  std::string sample_prefix(std::string_view record, std::string_view scope_id,
                            std::string_view suffix = {}) const;
  void write_summary_descriptors(std::ostream &output, std::string_view scope_id) const;
  void write_summary_samples(std::ostream &output, std::string_view scope_id,
                             const SampleSummarySnapshot &snapshot) const;

private:
  std::string name_;
  std::string unit_;
  std::string description_;
  std::string domain_;
  std::string kind_;
  std::string value_type_;
};

/// @brief Concurrent saturating counter. A coherent multi-metric snapshot requires quiescence.
class RegisteredCounter final : public Metric {
public:
  RegisteredCounter(std::string name, std::string unit, std::string description,
                    std::string domain);
  void increment() noexcept { add(1); }
  void add(uint64_t amount) noexcept;
  [[nodiscard]] uint64_t value() const noexcept { return value_.load(std::memory_order_relaxed); }
  [[nodiscard]] bool overflowed() const noexcept {
    return overflowed_.load(std::memory_order_relaxed);
  }
  void write_sample(std::ostream &output, std::string_view scope_id) const;

private:
  std::atomic<uint64_t> value_{0};
  std::atomic<bool> overflowed_{false};
};

/// @brief Registered signed current value without implicit cross-scope reduction.
/// @details Exported with the standard metric kind "gauge" and instantaneous temporality.
/// Unavailable until set() or add(), including an explicit zero update.
/// Export requires producer quiescence, as for the other registered metrics.
class RegisteredSampledValue final : public Metric {
public:
  RegisteredSampledValue(std::string name, std::string unit, std::string description,
                         std::string domain);
  void add(int64_t amount) noexcept;
  void set(int64_t value) noexcept {
    value_.store(value, std::memory_order_relaxed);
    available_.store(true, std::memory_order_release);
  }
  [[nodiscard]] int64_t value() const noexcept { return value_.load(std::memory_order_relaxed); }
  [[nodiscard]] bool available() const noexcept {
    return available_.load(std::memory_order_acquire);
  }
  void write_sample(std::ostream &output, std::string_view scope_id) const;

private:
  std::atomic<int64_t> value_{0};
  std::atomic<bool> overflowed_{false};
  std::atomic<bool> available_{false};
};

/// @brief Fixed buckets protected by a metric-local lock; recording never allocates.
class RegisteredHistogram final : public Metric {
public:
  RegisteredHistogram(std::string name, std::string unit, std::string description,
                      std::string domain, Histogram histogram);
  void observe(double value) noexcept;
  bool matches_bounds(std::span<const double> bounds) const;
  void write_descriptor(std::ostream &output, std::string_view scope_id) const;
  void write_sample(std::ostream &output, std::string_view scope_id) const;

private:
  mutable std::mutex mutex_;
  Histogram histogram_;
};

/// @brief Concurrent sample moments exported as independently typed scalar quantities.
class RegisteredSampleSummary final : public Metric {
public:
  RegisteredSampleSummary(std::string name, std::string unit, std::string description,
                          std::string domain);
  void observe(double value) noexcept;
  void write_descriptor(std::ostream &output, std::string_view scope_id) const;
  void write_sample(std::ostream &output, std::string_view scope_id) const;

private:
  mutable std::mutex mutex_;
  SampleSummary summary_;
};

/// @brief Atomic shared ownership of concrete metric storage. The metric is
/// accessed through value; retained handles remain usable after their scope or
/// session is destroyed. No ownership conversion to the descriptor base exists.
using CounterHandle = util::IntrusiveSharedPtr<util::RefCounted<RegisteredCounter>>;
using SampledValueHandle = util::IntrusiveSharedPtr<util::RefCounted<RegisteredSampledValue>>;
using HistogramHandle = util::IntrusiveSharedPtr<util::RefCounted<RegisteredHistogram>>;
using SampleSummaryHandle = util::IntrusiveSharedPtr<util::RefCounted<RegisteredSampleSummary>>;

class Scope;
using ScopeHandle = util::IntrusiveSharedPtr<util::RefCounted<Scope>>;
class Session;
using SessionHandle = util::IntrusiveSharedPtr<util::RefCounted<Session>>;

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

namespace detail {

inline constexpr std::string_view kSummaryFields[] = {"count",   "sum",  "minimum",
                                                      "maximum", "mean", "variance"};

} // namespace detail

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

inline Metric::Metric(std::string name, std::string unit, std::string description,
                      std::string domain, std::string kind, std::string value_type)
    : name_(std::move(name)), unit_(std::move(unit)), description_(std::move(description)),
      domain_(std::move(domain)), kind_(std::move(kind)), value_type_(std::move(value_type)) {}

inline bool Metric::matches(std::string_view unit, std::string_view description,
                            std::string_view domain, std::string_view kind,
                            std::string_view value_type) const {
  return unit_ == unit && description_ == description && domain_ == domain && kind_ == kind &&
         value_type_ == value_type;
}

inline bool Metric::reserves_name(std::string_view name) const {
  if (name == name_)
    return true;
  if ((kind_ != "histogram" && kind_ != "summary") || !name.starts_with(name_) ||
      name.size() <= name_.size() || name[name_.size()] != '.')
    return false;
  name.remove_prefix(name_.size() + 1);
  return std::find(std::begin(detail::kSummaryFields), std::end(detail::kSummaryFields), name) !=
         std::end(detail::kSummaryFields);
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
    if (snapshot.invalid || snapshot.count == 0)
      output << ",\"value\":null,\"availability\":\"unavailable\"}\n";
    else
      output << std::format(",\"value\":{:.17g}}}\n", value);
  }
}

inline RegisteredCounter::RegisteredCounter(std::string name, std::string unit,
                                            std::string description, std::string domain)
    : Metric(std::move(name), std::move(unit), std::move(description), std::move(domain), "counter",
             "u64") {}

inline void RegisteredCounter::add(uint64_t amount) noexcept {
  uint64_t current = value_.load(std::memory_order_relaxed);
  for (;;) {
    const bool overflow = amount > std::numeric_limits<uint64_t>::max() - current;
    const uint64_t next = overflow ? std::numeric_limits<uint64_t>::max() : current + amount;
    if (value_.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
      if (overflow)
        overflowed_.store(true, std::memory_order_relaxed);
      return;
    }
  }
}

inline void RegisteredCounter::write_sample(std::ostream &output, std::string_view scope_id) const {
  output << sample_prefix("sample", scope_id)
         << std::format(",\"value\":\"{}\",\"overflow\":{}}}\n", value(), overflowed());
}

inline RegisteredSampledValue::RegisteredSampledValue(std::string name, std::string unit,
                                                      std::string description, std::string domain)
    : Metric(std::move(name), std::move(unit), std::move(description), std::move(domain), "gauge",
             "i64") {}

inline void RegisteredSampledValue::add(int64_t amount) noexcept {
  int64_t current = value_.load(std::memory_order_relaxed);
  for (;;) {
    const bool high = amount > 0 && current > std::numeric_limits<int64_t>::max() - amount;
    const bool low = amount < 0 && current < std::numeric_limits<int64_t>::min() - amount;
    const int64_t next = high  ? std::numeric_limits<int64_t>::max()
                         : low ? std::numeric_limits<int64_t>::min()
                               : current + amount;
    if (value_.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
      if (high || low)
        overflowed_.store(true, std::memory_order_relaxed);
      available_.store(true, std::memory_order_release);
      return;
    }
  }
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

inline RegisteredHistogram::RegisteredHistogram(std::string name, std::string unit,
                                                std::string description, std::string domain,
                                                Histogram histogram)
    : Metric(std::move(name), std::move(unit), std::move(description), std::move(domain),
             "histogram", "f64"),
      histogram_(std::move(histogram)) {}

inline void RegisteredHistogram::observe(double value) noexcept {
  std::lock_guard lock(mutex_);
  histogram_.record(value);
}

inline bool RegisteredHistogram::matches_bounds(std::span<const double> bounds) const {
  std::lock_guard lock(mutex_);
  const HistogramSnapshot snapshot = histogram_.snapshot();
  return std::equal(bounds.begin(), bounds.end(), snapshot.upper_bounds.begin(),
                    snapshot.upper_bounds.end());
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

inline RegisteredSampleSummary::RegisteredSampleSummary(std::string name, std::string unit,
                                                        std::string description, std::string domain)
    : Metric(std::move(name), std::move(unit), std::move(description), std::move(domain), "summary",
             "f64") {}

inline void RegisteredSampleSummary::observe(double value) noexcept {
  std::lock_guard lock(mutex_);
  summary_.record(value);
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
  if (!config.enabled)
    return false;
  if (config.include.empty())
    return true;
  for (const std::string &pattern : config.include) {
    if (pattern == name ||
        (pattern.ends_with('*') &&
         name.starts_with(std::string_view(pattern).substr(0, pattern.size() - 1))))
      return true;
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
  for (const MetricHandle &metric : metrics_)
    if (descriptor(metric).name() == name)
      return &metric;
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
  if (!selected(name))
    return {};
  if (domain.empty())
    domain = config_->value.default_domain;
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<CounterHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "counter", "u64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, false))
    return {};
  auto result = CounterHandle::make(std::move(name), std::move(unit), std::move(description),
                                    std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline SampledValueHandle Scope::sampled_value(std::string name, std::string unit,
                                               std::string description, std::string domain) {
  if (!selected(name))
    return {};
  if (domain.empty())
    domain = config_->value.default_domain;
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<SampledValueHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "gauge", "i64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, false))
    return {};
  auto result = SampledValueHandle::make(std::move(name), std::move(unit), std::move(description),
                                         std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline HistogramHandle Scope::histogram(std::string name, std::string unit, std::string description,
                                        std::span<const double> bounds, std::string domain) {
  if (!selected(name))
    return {};
  if (domain.empty())
    domain = config_->value.default_domain;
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
  if (!can_register(name, true))
    return {};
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
  if (metadata_)
    metadata_(output);
  output << ",\"attributes\":{";
  bool first = true;
  for (const auto &[key, value] : attributes_) {
    if (!first)
      output << ',';
    first = false;
    output << json_string(key) << ':' << json_string(value);
  }
  output << "}}\n";
  for (const MetricHandle &metric : metrics_)
    std::visit([&](const auto &handle) { handle->value.write_descriptor(output, id_); }, metric);
}

inline void Scope::set_attribute(std::string key, std::string value) {
  std::lock_guard lock(mutex_);
  attributes_.insert_or_assign(std::move(key), std::move(value));
}

inline SampleSummaryHandle Scope::sample_summary(std::string name, std::string unit,
                                                 std::string description, std::string domain) {
  if (!selected(name))
    return {};
  if (domain.empty())
    domain = config_->value.default_domain;
  std::lock_guard lock(mutex_);
  if (const MetricHandle *existing = find(name)) {
    const auto *typed = std::get_if<SampleSummaryHandle>(existing);
    if (!typed || !(*typed)->value.matches(unit, description, domain, "summary", "f64")) {
      reject_registration(name);
      return {};
    }
    return *typed;
  }
  if (!can_register(name, true))
    return {};
  auto result = SampleSummaryHandle::make(std::move(name), std::move(unit), std::move(description),
                                          std::move(domain));
  metrics_.push_back(result);
  return result;
}

inline void Scope::write_samples(std::ostream &output) const {
  std::lock_guard lock(mutex_);
  for (const MetricHandle &metric : metrics_)
    std::visit([&](const auto &handle) { handle->value.write_sample(output, id_); }, metric);
}

inline Session::Session(ConstructionKey, const Config &config)
    : config_(ConfigHandle::make(config)) {}

inline util::FailureOr<SessionHandle> Session::create(const Config &config,
                                                      util::DiagnosticEmitter emit_error) {
  if (!config.enabled)
    return SessionHandle{};
  if (config.format != "jsonl" || config.directory.empty() || config.schema.empty())
    return emit_error.emit()
           << "statistics requires jsonl output and a nonempty directory and schema";
  for (const std::string &pattern : config.include) {
    const size_t wildcard = pattern.find('*');
    if (pattern.empty() || (wildcard != std::string::npos && wildcard != pattern.size() - 1))
      return emit_error.emit() << "statistics.include accepts metric names or trailing-* prefixes";
  }
  std::error_code error;
  std::filesystem::create_directories(config.directory, error);
  if (error)
    return emit_error.emit() << "cannot create statistics directory: " << error.message();
  auto session = SessionHandle::make(ConstructionKey{}, config);
  static std::atomic<uint64_t> sequence{0};
  const auto timestamp = std::chrono::system_clock::now().time_since_epoch().count();
  for (unsigned attempt = 0; attempt != 16; ++attempt) {
    session->value.run_id_ = std::format("{}-{}", timestamp, sequence.fetch_add(1));
    session->value.output_path_ =
        (std::filesystem::path(config.directory) / (session->value.run_id_ + ".jsonl")).string();
    session->value.output_ = std::fopen(session->value.output_path_.c_str(), "wx");
    if (session->value.output_)
      return session;
    if (errno != EEXIST)
      break;
  }
  return emit_error.emit() << "cannot open statistics output: " << std::strerror(errno);
}

inline Session::~Session() {
  if (output_)
    std::fclose(output_);
}

inline ScopeHandle Session::scope(std::string key, std::string name, MetadataWriter metadata) {
  std::lock_guard lock(mutex_);
  if (finished_)
    return {};
  if (const auto existing = scopes_.find(key); existing != scopes_.end())
    return existing->second;
  auto result = ScopeHandle::make(std::to_string(scopes_.size()), std::move(name), config_,
                                  std::move(metadata));
  scopes_.emplace(std::move(key), result);
  return result;
}

inline ScopeHandle Session::find_scope(std::string_view key) {
  std::lock_guard lock(mutex_);
  if (finished_)
    return {};
  const auto scope = scopes_.find(key);
  return scope == scopes_.end() ? nullptr : scope->second;
}

inline void Session::finish(bool complete, MetadataWriter run_metadata,
                            MetadataWriter footer_metadata) {
  std::lock_guard lock(mutex_);
  if (finished_)
    return;
  finished_ = true;
  for (const auto &[key, scope] : scopes_)
    if (scope->value.registration_failed())
      complete = false;
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin_).count();
  std::ostringstream output;
  output << std::format("{{\"schema\":{},\"record\":\"run\",\"run_id\":{},"
                        "\"host_seconds\":{:.17g}",
                        json_string(config_->value.schema), json_string(run_id_), elapsed);
  if (run_metadata)
    run_metadata(output);
  output << "}\n";
  for (const auto &[key, scope] : scopes_)
    scope->value.write_descriptors(output);
  output << std::format(
      "{{\"record\":\"snapshot_begin\",\"snapshot_id\":\"1\",\"epoch\":\"0\",\"complete\":{}}}\n",
      complete);
  for (const auto &[key, scope] : scopes_)
    scope->value.write_samples(output);
  output << "{\"record\":\"snapshot_end\",\"snapshot_id\":\"1\",\"epoch\":\"0\"}\n";
  output << std::format("{{\"record\":\"session_end\",\"complete\":{}", complete);
  if (footer_metadata)
    footer_metadata(output);
  output << "}\n";
  const std::string contents = std::move(output).str();
  if (std::fwrite(contents.data(), 1, contents.size(), output_) != contents.size() ||
      std::fflush(output_) != 0)
    util::Logger::warn("cannot write statistics output '", output_path_,
                       "': ", std::strerror(errno));
}

} // namespace stats
