// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vmm/vfu/guest_region_map.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace rocjitsu {

bool GuestRegionMap::insert(const simdojo::DmaRegion &region, std::byte *host_address,
                            uint64_t covered_length) {
  covered_length = std::min<uint64_t>(covered_length, region.length);
  // A host address promises the whole window, so a window covered short of
  // its length never keeps one.
  if (covered_length < region.length) {
    host_address = nullptr;
  }
  const auto [entry, inserted] = regions_.try_emplace(
      region.guest_phys,
      Window{.region = region, .host_address = host_address, .covered_length = covered_length});
  if (inserted) {
    return true;
  }
  // The address and the covered length always follow the latest report, even
  // for a window that is otherwise unchanged, so a lookup can never hand out an
  // address the transport has since replaced or admit bytes it no longer maps.
  entry->second.host_address = host_address;
  entry->second.covered_length = covered_length;
  // A window at a known address but a different length is a different window,
  // so it replaces the stale record rather than being ignored: a later transfer
  // splitting on the old boundary would refuse a range that is now valid.
  if (entry->second.region.length != region.length) {
    entry->second.region = region;
    return true;
  }
  return false;
}

void GuestRegionMap::erase(const simdojo::DmaRegion &region) { regions_.erase(region.guest_phys); }

void GuestRegionMap::clear() { regions_.clear(); }

const GuestRegionMap::Window *GuestRegionMap::containing(uint64_t guest_phys) const {
  const std::map<uint64_t, Window>::const_iterator after = regions_.upper_bound(guest_phys);
  if (after == regions_.begin()) {
    return nullptr;
  }
  const Window &candidate = std::prev(after)->second;
  const simdojo::DmaRegion &region = candidate.region;
  // A window's length reaches this from a vfio-user client, so it is not trusted
  // to be sane: a length that wraps past the end of the address space would make
  // `end` small and the containment test below succeed for an address the window
  // does not hold. A zero-length window contains nothing either.
  if (region.length == 0 ||
      region.length > std::numeric_limits<uint64_t>::max() - region.guest_phys) {
    return nullptr;
  }
  const uint64_t end = region.guest_phys + region.length;
  if (guest_phys < region.guest_phys || guest_phys >= end) {
    return nullptr;
  }
  return &candidate;
}

bool GuestRegionMap::overlaps(uint64_t guest_phys, uint64_t length) const {
  if (length == 0) {
    return false;
  }
  const auto next = regions_.lower_bound(guest_phys);
  return (next != regions_.end() && next->first - guest_phys < length) || containing(guest_phys);
}

std::size_t GuestRegionMap::bytes_until_end(uint64_t guest_phys) const {
  const Window *window = containing(guest_phys);
  if (window == nullptr) {
    return 0;
  }
  return static_cast<std::size_t>(window->region.guest_phys + window->region.length - guest_phys);
}

bool GuestRegionMap::reaches_uncovered(uint64_t guest_phys, uint64_t length) const {
  if (length == 0) {
    return false;
  }
  // The last byte, not one past it, so that a span ending at the top of the
  // address space does not wrap.
  const uint64_t last = length - 1 > std::numeric_limits<uint64_t>::max() - guest_phys
                            ? std::numeric_limits<uint64_t>::max()
                            : guest_phys + (length - 1);
  // The window that may hold the first byte is the last one starting at or
  // below it. Every later window the span reaches starts at or below `last`.
  std::map<uint64_t, Window>::const_iterator window = regions_.upper_bound(guest_phys);
  if (window != regions_.begin()) {
    --window;
  }
  for (; window != regions_.end() && window->first <= last; ++window) {
    const Window &candidate = window->second;
    const simdojo::DmaRegion &region = candidate.region;
    if (candidate.covered_length >= region.length ||
        region.length > std::numeric_limits<uint64_t>::max() - region.guest_phys) {
      continue;
    }
    // The uncovered part is [first_uncovered, region end). It is not empty,
    // so its last byte exists.
    const uint64_t first_uncovered = region.guest_phys + candidate.covered_length;
    const uint64_t last_uncovered = region.guest_phys + region.length - 1;
    if (guest_phys <= last_uncovered && first_uncovered <= last) {
      return true;
    }
  }
  return false;
}

std::byte *GuestRegionMap::host_span(uint64_t guest_phys, std::size_t length,
                                     simdojo::DmaAccess needed) const {
  const Window *window = containing(guest_phys);
  if (window == nullptr || window->host_address == nullptr ||
      !simdojo::contains(window->region.access, needed)) {
    return nullptr;
  }
  const uint64_t offset = guest_phys - window->region.guest_phys;
  if (length > window->region.length - offset) {
    return nullptr;
  }
  return window->host_address + offset;
}

} // namespace rocjitsu
