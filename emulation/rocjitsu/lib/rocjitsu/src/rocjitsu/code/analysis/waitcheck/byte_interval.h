// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace rocjitsu::waitcheck_detail {

// Half-open byte offsets from a single proven base in a bounded memory segment.
struct ByteInterval {
  uint32_t begin, end;

  static constexpr std::optional<ByteInterval> within(uint32_t offset, uint32_t width,
                                                      uint32_t segment_size) {
    if (width == 0 || offset > segment_size || width > segment_size - offset) {
      return std::nullopt;
    }
    return ByteInterval{offset, offset + width};
  }

  bool operator==(const ByteInterval &) const = default;
};

// Cover the bytes of both intervals. Either unknown interval makes the result unknown.
constexpr std::optional<ByteInterval> join_intervals(std::optional<ByteInterval> a,
                                                     std::optional<ByteInterval> b) {
  if (!a || !b) {
    return std::nullopt;
  }
  return ByteInterval{std::min(a->begin, b->begin), std::max(a->end, b->end)};
}

enum class IntervalRelation { Unknown, Disjoint, Identical, Overlap };

constexpr IntervalRelation compare_intervals(std::optional<ByteInterval> a,
                                             std::optional<ByteInterval> b) {
  if (!a || !b) {
    return IntervalRelation::Unknown;
  }
  if (a->begin == b->begin && a->end == b->end) {
    return IntervalRelation::Identical;
  }
  if (a->end <= b->begin || b->end <= a->begin) {
    return IntervalRelation::Disjoint;
  }
  return IntervalRelation::Overlap;
}

} // namespace rocjitsu::waitcheck_detail
