// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// A half-open byte range [start, end).
struct Interval {
  int start;
  int end;
};

/// Intervals stored in place up to a small count, so that the typical LDS
/// access needs no heap allocation. Larger sets move to the heap.
class SmallIntervalVector {
public:
  static constexpr size_t kInlineCapacity = 4;

  SmallIntervalVector() = default;
  SmallIntervalVector(const SmallIntervalVector &) = default;
  SmallIntervalVector &operator=(const SmallIntervalVector &) = default;
  SmallIntervalVector(SmallIntervalVector &&other) noexcept
      : inline_(other.inline_), heap_(std::move(other.heap_)), size_(other.size_) {
    other.clear();
  }
  SmallIntervalVector &operator=(SmallIntervalVector &&other) noexcept {
    if (this != &other) {
      inline_ = other.inline_;
      heap_ = std::move(other.heap_);
      size_ = other.size_;
      other.clear();
    }
    return *this;
  }

  bool empty() const { return size_ == 0; }
  size_t size() const { return size_; }
  Interval *begin() { return data(); }
  Interval *end() { return data() + size_; }
  const Interval *begin() const { return data(); }
  const Interval *end() const { return data() + size_; }
  Interval &operator[](size_t i) { return data()[i]; }
  const Interval &operator[](size_t i) const { return data()[i]; }
  Interval &back() { return data()[size_ - 1]; }

  void push_back(Interval interval) {
    if (heap_.empty() && size_ < kInlineCapacity) {
      inline_[size_++] = interval;
      return;
    }
    if (heap_.empty()) {
      heap_.reserve(std::max(heap_.capacity(), 2 * kInlineCapacity));
      heap_.assign(inline_.begin(), inline_.begin() + size_);
    }
    heap_.push_back(interval);
    ++size_;
  }

  /// Keep the first `n` intervals. Only shrinks.
  void resize(size_t n) {
    assert(n <= size_);
    if (!heap_.empty()) {
      heap_.resize(n);
    }
    size_ = n;
  }

  /// Reserve heap capacity for `n` intervals when they cannot all stay inline.
  /// While the heap is empty the intervals remain inline until they overflow.
  void reserve(size_t n) {
    if (n > kInlineCapacity) {
      heap_.reserve(n);
    }
  }

  void clear() {
    heap_.clear();
    size_ = 0;
  }

private:
  Interval *data() { return heap_.empty() ? inline_.data() : heap_.data(); }
  const Interval *data() const { return heap_.empty() ? inline_.data() : heap_.data(); }

  // The heap holds every interval once the set outgrows inline storage.
  std::array<Interval, kInlineCapacity> inline_{};
  std::vector<Interval> heap_;
  size_t size_ = 0;
};

/// A set of non-overlapping, sorted intervals. Built by appending intervals
/// (with opportunistic back-merging), then finalized via sort + merge.
///
/// Typical usage:
///   IntervalSet s;
///   s.reserve(n);
///   for (...) s.append(lo, hi);   // O(1) each, merges with back if adjacent
///   s.finalize();                  // sort + merge for the general case
///
/// After finalize(), intervals are sorted by start and non-overlapping.
class IntervalSet {
public:
  /// Append [start, end). If adjacent/overlapping with the last interval,
  /// merges in O(1). Otherwise pushes a new entry.
  void append(int start, int end) {
    assert(start < end && "Interval must be non-empty");
    if (!intervals.empty() && start <= intervals.back().end && intervals.back().start <= end) {
      intervals.back().start = std::min(intervals.back().start, start);
      intervals.back().end = std::max(intervals.back().end, end);
    } else {
      intervals.push_back({start, end});
    }
  }

  /// Sort by start and merge overlapping/adjacent intervals. Idempotent.
  void finalize() {
    if (intervals.size() <= 1) {
      return;
    }
    std::ranges::sort(intervals, {}, &Interval::start);
    size_t out = 0;
    for (size_t i = 1; i < intervals.size(); ++i) {
      if (intervals[i].start <= intervals[out].end) {
        intervals[out].end = std::max(intervals[out].end, intervals[i].end);
      } else {
        intervals[++out] = std::move(intervals[i]);
      }
    }
    intervals.resize(out + 1);
  }

  void reserve(size_t n) { intervals.reserve(n); }

  /// Populate directly from an already-finalized (sorted, non-overlapping) set
  /// shifted by `shift` bytes, skipping per-interval merge checks and sorting.
  void assignFinalizedShifted(std::span<const Interval> relative, int shift) {
    intervals.clear();
    intervals.reserve(relative.size());
    for (const Interval &iv : relative) {
      intervals.push_back({iv.start + shift, iv.end + shift});
    }
  }

  bool empty() const { return intervals.empty(); }

  /// Number of disjoint intervals.
  size_t size() const { return intervals.size(); }

  /// Total number of bytes covered by all intervals.
  int getTotalBytes() const {
    int total = 0;
    for (const auto &iv : intervals) {
      total += iv.end - iv.start;
    }
    return total;
  }

  /// Check whether a byte address falls within any interval. The early-exit
  /// optimization assumes intervals are sorted (i.e. finalize() was called).
  bool contains(int byte) const {
    for (const auto &iv : intervals) {
      if (byte < iv.start) {
        return false; // sorted: no later interval can contain it
      }
      if (byte < iv.end) {
        return true;
      }
    }
    return false;
  }

  /// Check whether [qStart, qEnd) overlaps any interval. Uses binary search.
  /// Requires intervals to be sorted (i.e. finalize() was called).
  ///
  /// For sorted non-overlapping intervals, iv[i].end < iv[i+1].start (strict
  /// inequality -- equal endpoints would have been merged). So the only
  /// candidate is the last interval with start < qEnd: if its end > qStart,
  /// it overlaps; otherwise no interval does.
  bool overlapsRange(int qStart, int qEnd) const {
    // Find first interval with start >= qEnd.
    auto it = std::ranges::lower_bound(intervals, qEnd, {}, &Interval::start);
    // The candidate is the interval just before it.
    if (it == intervals.begin()) {
      return false;
    }
    --it;
    return it->end > qStart;
  }

  /// Return the lowest byte of [qStart, qEnd) that some interval covers, or
  /// nullopt if none does, including for an empty query. Requires intervals to
  /// be sorted (finalize()).
  std::optional<int> firstOverlap(int qStart, int qEnd) const {
    if (const auto range = firstOverlapRange(qStart, qEnd)) {
      return range->start;
    }
    return std::nullopt;
  }

  /// Return the first contiguous range shared with [qStart, qEnd), or nullopt
  /// if there is none. Requires finalized intervals.
  ///
  /// Sorted non-overlapping intervals also have sorted ends, so the first
  /// interval ending after qStart is the only candidate for the lowest byte.
  std::optional<Interval> firstOverlapRange(int qStart, int qEnd) const {
    if (qStart >= qEnd) {
      return std::nullopt;
    }
    auto it = std::ranges::upper_bound(intervals, qStart, {}, &Interval::end);
    if (it == intervals.end() || it->start >= qEnd) {
      return std::nullopt;
    }
    return Interval{std::max(it->start, qStart), std::min(it->end, qEnd)};
  }

  auto begin() const { return intervals.begin(); }
  auto end() const { return intervals.end(); }

private:
  SmallIntervalVector intervals;
};

} // namespace rocjitsu::plugins::race_detector
