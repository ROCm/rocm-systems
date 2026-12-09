// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::plugins::race_detector {

/// Remembers the LDS byte footprint of recently executed instructions in which
/// every active lane accesses the same number of bytes.
///
/// The union of the lane ranges depends only on each lane's offset from a base
/// address, so a later execution whose lanes have the same offsets has the same
/// footprint shifted to its own base. A lookup compares every active lane's
/// offset, so a returned shape is exact for the current addresses. The caller
/// still checks that the shifted range fits its bounds.
class LdsFootprintCache {
public:
  static constexpr size_t kMaxSets = 2;
  static constexpr size_t kMaxLanes = 64;

  /// Lanes and addresses of up to two address sets, as the DS pipeline supplies them.
  struct Access {
    uint64_t pc;
    uint32_t lane_bytes;
    uint32_t lane_count;
    std::array<uint64_t, kMaxSets> lanes;
    std::array<std::span<const uint64_t>, kMaxSets> addresses;
  };

  class Shape {
  public:
    /// Lowest and highest lane addresses relative to the base.
    int64_t lowest() const { return lowest_; }
    int64_t highest() const { return highest_; }

    /// Append the footprint for an execution at `base`.
    void appendTo(IntervalSet &intervals, uint64_t base) const {
      if (intervals.empty()) {
        intervals.assignFinalizedShifted(
            std::span<const Interval>(relative_.begin(), relative_.size()),
            static_cast<int>(base));
        return;
      }
      intervals.reserve(intervals.size() + relative_.size());
      for (const Interval &interval : relative_) {
        intervals.append(static_cast<int>(base + interval.start),
                         static_cast<int>(base + interval.end));
      }
    }

  private:
    friend class LdsFootprintCache;
    bool valid_ = false;
    uint64_t pc_ = 0;
    uint32_t lane_bytes_ = 0;
    uint32_t lane_count_ = 0;
    std::array<uint64_t, kMaxSets> lanes_{};
    std::array<std::array<uint64_t, kMaxLanes>, kMaxSets> offsets_{};
    int64_t lowest_ = 0;
    int64_t highest_ = 0;
    SmallIntervalVector relative_;
  };

  /// The address of the first active lane in the first address set that has one.
  static std::optional<uint64_t> base(const Access &access) {
    for (size_t set = 0; set < kMaxSets; ++set) {
      if (access.lanes[set]) {
        return access.addresses[set][std::countr_zero(access.lanes[set])];
      }
    }
    return std::nullopt;
  }

  /// The stored shape whose lanes have the same offsets from `base`, or null.
  const Shape *find(const Access &access, uint64_t base) const {
    const Shape &shape = slot(access.pc);
    if (!shape.valid_ || shape.pc_ != access.pc || shape.lane_bytes_ != access.lane_bytes ||
        shape.lane_count_ != access.lane_count || shape.lanes_ != access.lanes) {
      return nullptr;
    }
    uint64_t mismatch = 0;
    for (size_t set = 0; set < kMaxSets; ++set) {
      if (!access.lanes[set]) {
        continue;
      }
      const uint64_t lanes = access.lanes[set];
      const uint64_t *addresses = access.addresses[set].data();
      const uint64_t *offsets = shape.offsets_[set].data();
      for (uint32_t lane = 0; lane < access.lane_count; ++lane) {
        const uint64_t active = 0 - ((lanes >> lane) & 1);
        mismatch |= (addresses[lane] - base - offsets[lane]) & active;
      }
    }
    return mismatch == 0 ? &shape : nullptr;
  }

  /// Remember a footprint in which every active lane kept `access.lane_bytes` bytes.
  /// @pre `intervals` is finalized and is the union of those lane ranges.
  void store(const Access &access, uint64_t base, const IntervalSet &intervals) {
    Shape &shape = slot(access.pc);
    shape.valid_ = true;
    shape.pc_ = access.pc;
    shape.lane_bytes_ = access.lane_bytes;
    shape.lane_count_ = access.lane_count;
    shape.lanes_ = access.lanes;
    shape.lowest_ = std::numeric_limits<int64_t>::max();
    shape.highest_ = std::numeric_limits<int64_t>::min();
    for (size_t set = 0; set < kMaxSets; ++set) {
      shape.offsets_[set].fill(0);
      for (uint64_t lanes = access.lanes[set]; lanes; lanes &= lanes - 1) {
        const auto lane = static_cast<uint32_t>(std::countr_zero(lanes));
        const uint64_t offset = access.addresses[set][lane] - base;
        shape.offsets_[set][lane] = offset;
        shape.lowest_ = std::min(shape.lowest_, static_cast<int64_t>(offset));
        shape.highest_ = std::max(shape.highest_, static_cast<int64_t>(offset));
      }
    }
    shape.relative_.clear();
    for (const Interval &interval : intervals) {
      shape.relative_.push_back({static_cast<int>(interval.start - static_cast<int64_t>(base)),
                                 static_cast<int>(interval.end - static_cast<int64_t>(base))});
    }
  }

private:
  static constexpr size_t kSlots = 256;
  Shape &slot(uint64_t pc) { return slots_[(pc >> 2) % kSlots]; }
  const Shape &slot(uint64_t pc) const { return slots_[(pc >> 2) % kSlots]; }
  std::array<Shape, kSlots> slots_;
};

} // namespace rocjitsu::plugins::race_detector
