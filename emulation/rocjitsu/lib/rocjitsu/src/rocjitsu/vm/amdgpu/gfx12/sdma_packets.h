// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx11/sdma_packets.h"

namespace rocjitsu::amdgpu {

inline constexpr auto kGfx12SdmaPackets = [] {
  auto format = kGfx11SdmaPackets;
  format.rect = {
      .xy_last = 15, .z_last = 13, .pitch_first = 16, .slice_mask = UINT32_MAX, .endian_mask = 0};
  return format;
}();

} // namespace rocjitsu::amdgpu
