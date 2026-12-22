// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file statistics_metrics.h
/// @brief Accumulators and registered metric updates for producers.
/// @details Include util/statistics.h for scope registration and JSONL export,
/// including the definitions of the inline metric writing functions.

#pragma once

#include "util/diagnostic.h"
#include "util/intrusive_shared_ptr.h"
#include "util/result.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <iterator>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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
          (index != 0 && upper_bounds[index - 1] >= upper_bounds[index])) {
        return emit_error.emit() << "histogram bounds must be finite and strictly increasing";
      }
    }
    return Histogram(upper_bounds);
  }

  void record(double value) noexcept {
    summary_.record(value);
    if (!std::isfinite(value)) {
      return;
    }
    const size_t bucket =
        static_cast<size_t>(std::lower_bound(upper_bounds_.begin(), upper_bounds_.end(), value) -
                            upper_bounds_.begin());
    counts_[bucket].increment();
  }

  /// @brief Add counts and sample moments from a histogram with identical bounds.
  util::Result merge(const Histogram &other, util::DiagnosticEmitter emit_error = {}) {
    if (upper_bounds_ != other.upper_bounds_) {
      return emit_error.emit() << "cannot merge histograms with different bounds";
    }
    for (size_t bucket = 0; bucket < counts_.size(); ++bucket) {
      counts_[bucket].merge(other.counts_[bucket]);
    }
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
  inline void write_descriptor(std::ostream &output, std::string_view scope_id) const;

protected:
  Metric(std::string name, std::string unit, std::string description, std::string domain,
         std::string kind, std::string value_type);
  ~Metric() = default;
  inline std::string sample_prefix(std::string_view record, std::string_view scope_id,
                                   std::string_view suffix = {}) const;
  inline void write_summary_descriptors(std::ostream &output, std::string_view scope_id) const;
  inline void write_summary_samples(std::ostream &output, std::string_view scope_id,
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
  inline void write_sample(std::ostream &output, std::string_view scope_id) const;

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
  inline void write_sample(std::ostream &output, std::string_view scope_id) const;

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
  inline void write_descriptor(std::ostream &output, std::string_view scope_id) const;
  inline void write_sample(std::ostream &output, std::string_view scope_id) const;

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
  inline void write_descriptor(std::ostream &output, std::string_view scope_id) const;
  inline void write_sample(std::ostream &output, std::string_view scope_id) const;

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

namespace detail {

inline constexpr std::string_view kSummaryFields[] = {"count",   "sum",  "minimum",
                                                      "maximum", "mean", "variance"};

} // namespace detail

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
  if (name == name_) {
    return true;
  }
  if ((kind_ != "histogram" && kind_ != "summary") || !name.starts_with(name_) ||
      name.size() <= name_.size() || name[name_.size()] != '.') {
    return false;
  }
  name.remove_prefix(name_.size() + 1);
  return std::find(std::begin(detail::kSummaryFields), std::end(detail::kSummaryFields), name) !=
         std::end(detail::kSummaryFields);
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
      if (overflow) {
        overflowed_.store(true, std::memory_order_relaxed);
      }
      return;
    }
  }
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
      if (high || low) {
        overflowed_.store(true, std::memory_order_relaxed);
      }
      available_.store(true, std::memory_order_release);
      return;
    }
  }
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

inline RegisteredSampleSummary::RegisteredSampleSummary(std::string name, std::string unit,
                                                        std::string description, std::string domain)
    : Metric(std::move(name), std::move(unit), std::move(description), std::move(domain), "summary",
             "f64") {}

inline void RegisteredSampleSummary::observe(double value) noexcept {
  std::lock_guard lock(mutex_);
  summary_.record(value);
}

} // namespace stats
