// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/prt_residency.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace rocjitsu::amdgpu {

inline uint64_t image_tap_misses(const ImageSampleAccess::Tap &tap) {
  return tap.translated.nonresident_lanes.value_or(0);
}

inline uint64_t image_tap_misses(const GraphicsSampleAccess::Tap &tap) { return tap.missing_lanes; }

// The pipeline issues one address set per filtered tap or multisample fragment.
template <typename State, typename Visit> bool visit_image_sample_taps(State &state, Visit visit) {
  auto apply = [&](auto &tap) {
    if constexpr (std::is_const_v<State>) {
      visit(std::as_const(tap));
    } else {
      visit(tap);
    }
  };
  if (state.image_sample) {
    for (auto &tap : state.image_sample->taps) {
      apply(tap);
    }
    return true;
  }
  if (state.graphics_sample) {
    for (auto &tap :
         std::span(state.graphics_sample->taps).first(state.graphics_sample->tap_count)) {
      apply(tap);
    }
    return true;
  }
  return false;
}

struct MemoryByteRange {
  uint64_t address;
  uint32_t bytes;
};

// A paired BVH instruction has two independently bounded slots. Each
// fetched node occupies 64 bytes, plus another 64 for a full-width box.
struct BvhNodeFetch {
  std::span<const uint64_t> addresses;
  std::array<uint64_t, 2> masks;

  template <typename Visit> void visit_ranges(Visit visit) const {
    for (uint64_t lanes = masks[0]; lanes; lanes &= lanes - 1) {
      const unsigned lane = std::countr_zero(lanes);
      visit(lane, MemoryByteRange{addresses[lane], (masks[1] >> lane) & 1 ? 128u : 64u});
    }
  }
};

inline BvhNodeFetch bvh_node_fetch(const VectorMemState &d, unsigned slot, uint64_t lanes) {
  const auto &pair = *d.bvh->pair;
  const auto &addresses = slot ? pair.second_address : d.per_lane_addr;
  lanes &= pair.inputs.fetch[slot];
  return {std::span(addresses).first(d.wf_size), {lanes, lanes & pair.box32[slot]}};
}

// Visit only participating elements of a lane or sample tap, splitting swizzled
// elements at the same unit boundaries as the memory pipeline.
template <typename Visit>
bool any_texel_byte_range(const VectorMemState &d, uint32_t lane, uint64_t base,
                          const ElementLaneMasks &element_lanes, Visit visit) {
  const uint64_t lane_bit = uint64_t{1} << lane;
  const bool swizzled = d.scratch_swizzle && (d.scratch_lane_mask & lane_bit);
  const uint32_t unit = d.scratch_swizzle_unit;
  const uint32_t first_byte = swizzled ? (base - d.scratch_addr_base_offset) % unit : 0;
  if (!swizzled && element_lanes.empty()) {
    return visit(MemoryByteRange{base, d.num_elems * d.elem_size});
  }
  for (uint32_t elem = 0; elem < d.num_elems; ++elem) {
    if (!element_lanes.empty() && !(element_lanes[elem] & lane_bit)) {
      continue;
    }
    uint32_t copied = elem * d.elem_size;
    const uint32_t end = copied + d.elem_size;
    while (copied < end) {
      const uint32_t logical = first_byte + copied;
      const uint64_t address = swizzled ? base - first_byte +
                                              uint64_t{logical / unit} * d.scratch_addr_stride +
                                              logical % unit
                                        : base + copied;
      const uint32_t size = swizzled ? std::min(end - copied, unit - logical % unit) : end - copied;
      if (visit(MemoryByteRange{address, size})) {
        return true;
      }
      copied += size;
    }
  }
  return false;
}

inline bool overlaps_nonresident_prt(MemoryByteRange access, const PrtRanges &ranges) {
  const auto it = std::ranges::upper_bound(ranges, access.address, {}, &PrtRange::end);
  return it != ranges.end() && access.bytes != 0 &&
         (it->begin <= access.address || it->begin - access.address < access.bytes);
}

inline uint64_t nonresident_texel_lanes(const VectorMemState &d,
                                        std::span<const uint64_t> addresses, uint64_t lanes,
                                        const PrtRanges *ranges) {
  if (!ranges || ranges->empty()) {
    return 0;
  }
  const auto overlaps = [&](MemoryByteRange access) {
    return overlaps_nonresident_prt(access, *ranges);
  };
  uint64_t missing = 0;
  while (lanes) {
    const auto lane = std::countr_zero(lanes);
    lanes &= lanes - 1;
    if (any_texel_byte_range(d, lane, addresses[lane], d.element_lane_masks, overlaps)) {
      missing |= uint64_t{1} << lane;
    }
  }
  return missing;
}

} // namespace rocjitsu::amdgpu
