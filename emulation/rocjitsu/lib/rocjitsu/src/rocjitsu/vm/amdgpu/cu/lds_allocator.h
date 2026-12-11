// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu::amdgpu {

/// Physical LDS reservations in address order. Erasing a reservation joins
/// the gaps on either side without moving any live workgroup's window.
class LdsAllocator {
public:
  struct Region {
    uint32_t base;
    uint32_t size;
    std::optional<uint64_t> workgroup;

    uint32_t end() const { return base + size; }
  };

  std::span<const Region> regions() const { return regions_; }
  uint32_t high_water_mark() const { return regions_.empty() ? 0 : regions_.back().end(); }

  bool fits(uint64_t bytes, uint32_t capacity, uint32_t count = 1) const {
    return first_fit(bytes, capacity, count).has_value();
  }

  /// The caller has checked placement and rounded the byte count to the
  /// target's allocation granule. A zero-byte workgroup needs no reservation.
  uint32_t reserve(uint64_t bytes, uint32_t capacity, std::optional<uint64_t> workgroup) {
    if (bytes == 0) {
      // Even an empty window can have a guest-visible base register.
      return high_water_mark();
    }
    const auto base = first_fit(bytes, capacity, 1);
    assert(base.has_value() && "LDS must fit before reserving a workgroup");
    const Region region{base.value(), static_cast<uint32_t>(bytes), workgroup};
    const auto pos = std::ranges::lower_bound(regions_, region.base, {}, &Region::base);
    regions_.insert(pos, region);
    return region.base;
  }

  void release(std::optional<uint64_t> workgroup) {
    std::erase_if(regions_, [&](const Region &region) { return region.workgroup == workgroup; });
  }

  template <typename Predicate> void release_if(Predicate predicate) {
    std::erase_if(regions_, predicate);
  }

  /// Install a validated checkpoint's physical reservations, including gaps.
  void restore(std::span<const Region> regions) { regions_.assign(regions.begin(), regions.end()); }

private:
  /// Cluster peers have equal size and can occupy separate gaps. Count
  /// complete regions in each gap exactly as repeated first-fit placement
  /// would, without allocating temporary state during admission.
  std::optional<uint32_t> first_fit(uint64_t bytes, uint32_t capacity, uint32_t count) const {
    if (bytes == 0 || count == 0) {
      return 0;
    }
    if (bytes > capacity || bytes * count > capacity) {
      return std::nullopt;
    }
    uint32_t base = 0;
    for (const Region &region : regions_) {
      const uint32_t gap = region.base - base;
      if (gap >= bytes * count) {
        return base;
      }
      if (gap >= bytes) {
        count -= static_cast<uint32_t>(gap / bytes);
      }
      base = region.end();
    }
    if (capacity - base >= bytes * count) {
      return base;
    }
    return std::nullopt;
  }

  std::vector<Region> regions_;
};

} // namespace rocjitsu::amdgpu
