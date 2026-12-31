// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstdint>

namespace rocjitsu::amdgpu {

/// A slice in a physical or wave-relative register file.
struct RegAllocation {
  uint32_t base = 0;
  uint32_t count = 0;

  [[nodiscard]] constexpr bool contains(uint32_t first, uint32_t width = 1) const {
    if (width == 0 || first < base) {
      return false;
    }
    const uint32_t offset = first - base;
    return offset < count && width <= count - offset;
  }
};

/// Both halves of a GFX10 wave64 address the same 32 words in a shared VGPR.
constexpr uint64_t shared_vgpr_lanes(uint64_t lanes) { return lanes | std::rotl(lanes, 32); }

} // namespace rocjitsu::amdgpu
