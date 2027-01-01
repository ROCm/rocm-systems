// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <cstdint>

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

inline constexpr uint64_t kCdna5PrivateTagMask = ~uint64_t{0} << 58;
inline constexpr uint64_t kCdna5PrivateWave64Bit = uint64_t{1} << 57;
inline constexpr uint64_t kCdna5PrivateSpaceMask = kCdna5PrivateTagMask | kCdna5PrivateWave64Bit;

/// @brief Encode SRC_FLAT_SCRATCH_BASE as specified in CDNA5 ISA §6.10.
/// @details The backing address is in bits 56:7 (wave32) or 56:8 (wave64).
/// Shaders add the lane number and the lane's private byte offset to this base.
inline constexpr uint64_t
encode_cdna5_flat_scratch_base(uint64_t private_base, uint64_t scratch_base, unsigned wave_size) {
  const unsigned shift = wave_size == 64 ? 8 : 7;
  const uint64_t scratch_field = (scratch_base & (kCdna5PrivateWave64Bit - 1)) >> shift;
  return (private_base & kCdna5PrivateTagMask) | (wave_size == 64 ? kCdna5PrivateWave64Bit : 0) |
         (scratch_field << 2);
}

/// @brief Read the architected FLAT_SCRATCH_BASE operand for this wave.
inline uint64_t flat_scratch_base_operand(const Wavefront &wf) {
  return wf.cu().arch() == rocjitsu::IsaFamily::Cdna5
             ? encode_cdna5_flat_scratch_base(wf.private_aperture_base(), wf.scratch_base(),
                                              wf.wf_size())
             : wf.scratch_base();
}

/// @brief Recover the wave32 backing VA specified by CDNA5 ISA §10.2.
/// @details The pointer names the backing and lane: {addr[51:2], addr[56:52], addr[1:0]}.
inline constexpr uint64_t decode_cdna5_private_address(uint64_t pointer) {
  const uint64_t lane = (pointer >> 52) & 31;
  const uint64_t dwords = (pointer >> 2) & ((uint64_t{1} << 50) - 1);
  return (dwords << 7) | (lane << 2) | (pointer & 3);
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
  if (layout == FlatPrivateLayout::EncodedLane) {
    const uint64_t pointer = address + segment_offset;
    const uint64_t tag = wf.private_aperture_base() & kCdna5PrivateTagMask;
    if (tag && (pointer & kCdna5PrivateSpaceMask) == tag) {
      return {decode_cdna5_private_address(pointer), true, true};
    }
    return {pointer};
  }
  uint64_t offset;
  if (wf.flat_pointer32()) {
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
