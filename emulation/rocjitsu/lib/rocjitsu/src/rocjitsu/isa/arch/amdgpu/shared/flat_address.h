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

/// Generic private pointers on CDNA5 (globally addressable scratch). SRC_FLAT_SCRATCH_BASE
/// reads { SH_MEM_BASES.PRIVATE_BASE[63:58], wave64, lane slot, SCRATCH_BASE >> 7 (wave32) or
/// >> 8 (wave64) at bits 51:2 / 50:2, 2'0 } and a lane's pointer adds lane << 52 (lane << 51)
/// and its private byte offset to it. The scratch hardware turns such a pointer back into the
/// dword-interleaved global address; the architected SCRATCH_BASE stays the raw backing address.
inline constexpr unsigned kEncodedPrivateTagShift = 58;
inline constexpr uint64_t kEncodedPrivateWave64Bit = uint64_t{1} << 57;
/// Bits 63:57 of a generic address: the private aperture tag and the wave64 flag.
inline constexpr uint64_t kEncodedPrivateTagMask = ~uint64_t{0} << 57;

inline constexpr unsigned encoded_private_lane_shift(unsigned wave_size) {
  return wave_size == 64 ? 51 : 52;
}

/// @brief SRC_FLAT_SCRATCH_BASE of a CDNA5 wave.
inline uint64_t encode_flat_scratch_base(uint64_t private_aperture_base, uint64_t scratch_base,
                                         unsigned wave_size) {
  const bool wave64 = wave_size == 64;
  const unsigned scratch_shift = wave64 ? 8 : 7;
  const uint64_t scratch_field =
      (scratch_base >> scratch_shift) & ((uint64_t{1} << (57 - scratch_shift)) - 1);
  return ((private_aperture_base >> kEncodedPrivateTagShift) << kEncodedPrivateTagShift) |
         (wave64 ? kEncodedPrivateWave64Bit : 0) | (scratch_field << 2);
}

/// @brief Value a source operand reads for SRC_FLAT_SCRATCH_BASE.
/// @details Only CDNA5 encodes it; every other architecture reads the raw scratch base.
inline uint64_t flat_scratch_base_operand(const Wavefront &wf) {
  return wf.cu().arch() == rocjitsu::IsaFamily::Cdna5
             ? encode_flat_scratch_base(wf.private_aperture_base(), wf.scratch_base(), wf.wf_size())
             : wf.scratch_base();
}

/// Map private bytes to the dword-interleaved scratch backing shared by all lanes.
constexpr uint64_t scratch_lane_address(uint64_t base, uint64_t offset, unsigned lane,
                                        unsigned wave_size) {
  return base + (offset / 4) * wave_size * 4 + uint64_t{lane} * 4 + offset % 4;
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
    // The private aperture tag and the wave size flag select the encoding, as in hardware;
    // an unprogrammed aperture has no tag to match.
    if (!wf.scratch_lane_size() || !wf.private_aperture_base()) {
      return {address + segment_offset};
    }
    const unsigned shift = encoded_private_lane_shift(wf.wf_size());
    const uint64_t base =
        encode_flat_scratch_base(wf.private_aperture_base(), wf.scratch_base(), wf.wf_size());
    const uint64_t lane_mask = uint64_t{wf.wf_size() - 1} << shift;
    const uint64_t without_lane = address & ~lane_mask;
    if (((without_lane ^ base) & kEncodedPrivateTagMask) != 0 || without_lane < base ||
        without_lane - base > UINT32_MAX) {
      return {address + segment_offset};
    }
    offset = without_lane - base;
    lane = (address & lane_mask) >> shift;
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
