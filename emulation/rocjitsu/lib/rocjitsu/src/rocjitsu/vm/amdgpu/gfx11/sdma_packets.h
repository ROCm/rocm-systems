// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx9/sdma_packets.h"

namespace rocjitsu::amdgpu {

inline constexpr auto kGfx11SdmaPackets = [] {
  auto format = kLegacyPackets;
  format.linear_count_mask = 0x3fffffff;
  format.broadcast_mask = 1u << 27;
  format.copy_wait_signal = true;
  format.fence_poll64 = true;
  return format;
}();

} // namespace rocjitsu::amdgpu
