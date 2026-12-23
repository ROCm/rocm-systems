// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <span>

namespace rocjitsu::amdgpu::detail {

/// Recognize three-word VFLAT, VGLOBAL and VBUFFER encodings by their format prefix.
[[nodiscard]] constexpr bool has_vflat_vglobal_vbuffer_format(std::span<const uint32_t> source) {
  if (source.size() != 3) {
    return false;
  }
  const uint32_t prefix = source[0] & 0xff000000u;
  return prefix == 0xec000000u || prefix == 0xee000000u || (source[0] & 0xfc000000u) == 0xc4000000u;
}

} // namespace rocjitsu::amdgpu::detail
