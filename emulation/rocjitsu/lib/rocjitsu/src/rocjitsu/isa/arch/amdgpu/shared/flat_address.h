// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

/// \NPI Qualify workgroup addressing and bounds when adding an ISA.
namespace rocjitsu::amdgpu {

enum class FlatPrivateLayout { None, Interleaved, EncodedLane };

/// @brief Generic-private backing layout for each supported architecture.
inline constexpr FlatPrivateLayout flat_private_layout(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
  case rocjitsu::IsaFamily::Rdna1:
  case rocjitsu::IsaFamily::Rdna2:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
  case rocjitsu::IsaFamily::Rdna4:
    return FlatPrivateLayout::Interleaved;
  case rocjitsu::IsaFamily::Cdna5:
    return FlatPrivateLayout::EncodedLane;
  default:
    return FlatPrivateLayout::None;
  }
}

/// Map private bytes to the dword-interleaved scratch backing shared by all lanes.
constexpr uint64_t scratch_lane_address(uint64_t base, uint64_t offset, unsigned lane,
                                        unsigned wave_size) {
  return base + (offset / 4) * wave_size * 4 + uint64_t{lane} * 4 + offset % 4;
}

/// ADDR[63:58], which selects the private aperture of a gfx1250 flat address.
inline constexpr unsigned kEncodedLanePrivateTagShift = 58;
inline constexpr uint64_t kEncodedLanePrivateTagMask = ~uint64_t{0} << kEncodedLanePrivateTagShift;

/// @brief The ADDR[63:58] bits that mark a gfx1250 flat address as private.
/// @details gfx1250 classifies a flat address as private when its top six bits
/// equal SH_MEM_BASES.PRIVATE_BASE[63:58], and FLAT_SCRATCH_BASE carries the
/// same bits so that compiled code can make that test on a generic pointer. A
/// private aperture without such bits would make every global pointer look
/// private, so use the lowest nonzero value in that case.
inline uint64_t encoded_lane_private_tag(const Wavefront &wf) {
  const uint64_t tag = wf.private_aperture_base() & kEncodedLanePrivateTagMask;
  return tag != 0 ? tag : uint64_t{1} << kEncodedLanePrivateTagShift;
}

struct FlatAddress {
  uint64_t value;
  bool private_address = false;
  bool swizzled = false;
  uint32_t private_offset = 0;
};

/// GFX11 and GFX12 select the FLAT segment before adding the instruction immediate.
/// GFX1250 tests the completed 64-bit address instead.
inline constexpr bool flat_selects_segment_before_offset(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4;
}

inline constexpr bool flat_in_shared_aperture(uint64_t pointer, uint64_t base, uint64_t limit) {
  return base && pointer >= base && pointer <= limit;
}

/// Pure address translation shared by execution and pre-execution wait planning.
inline FlatAddress translate_flat_address(const Wavefront &wf, uint64_t address, unsigned lane,
                                          FlatPrivateLayout layout, int32_t segment_offset = 0) {
  if (layout == FlatPrivateLayout::None) {
    return {address + segment_offset};
  }
  uint64_t offset;
  if (layout == FlatPrivateLayout::EncodedLane) {
    if (!wf.scratch_lane_size()) {
      return {address + segment_offset};
    }
    if ((address & kEncodedLanePrivateTagMask) != encoded_lane_private_tag(wf)) {
      return {address + segment_offset};
    }
    const uint64_t untagged = address & ~kEncodedLanePrivateTagMask;
    const unsigned shift = wf.wf_size() == 64 ? 51 : 52;
    const uint64_t mask = uint64_t{wf.wf_size() - 1} << shift;
    const uint64_t base = wf.scratch_base() & ~mask;
    const uint64_t without_lane = untagged & ~mask;
    if (without_lane < base || without_lane - base > UINT32_MAX) {
      return {address + segment_offset};
    }
    offset = without_lane - base;
    lane = (untagged & mask) >> shift;
  } else if (wf.flat_pointer32()) {
    const uint64_t base = wf.private_aperture_base();
    if (!base || address < base || address > wf.private_aperture_limit()) {
      return {address + segment_offset};
    }
    offset = address - base;
  } else {
    const uint32_t private_hi = wf.private_aperture_base() >> 32;
    if (!private_hi || static_cast<uint32_t>(address >> 32) != private_hi) {
      return {address + segment_offset};
    }
    offset = static_cast<uint32_t>(address);
  }
  // The private swizzle takes the low 32-bit lane offset.
  offset = static_cast<uint32_t>(offset + segment_offset);
  return {scratch_lane_address(wf.scratch_base(), offset, lane, wf.wf_size()), true, true,
          static_cast<uint32_t>(offset)};
}

inline uint64_t flat_vector_offset(uint64_t value, bool signed_offset, unsigned scale = 1) {
  return signed_offset ? static_cast<uint64_t>(int64_t{static_cast<int32_t>(value)} * scale)
                       : value;
}

} // namespace rocjitsu::amdgpu
