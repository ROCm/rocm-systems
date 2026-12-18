// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx12/sdma_packets.h"

namespace rocjitsu::amdgpu {

inline constexpr auto kGfx1250SdmaPackets = [] {
  auto format = kGfx12SdmaPackets;
  format.gcr = {.dwords = 6, .control = 3, .writeback = 1u << 15, .invalidate = 3u << 13};
  format.swap =
      SdmaSwapLayout{.header_mask = 0xc000ffff, .parameter_mask = 0x7c7c0000, .alignment = 32};
  format.generate_ptes = true;
  format.linear_signal_add = true;
  format.fill_repeats_dword = true;
  return format;
}();

} // namespace rocjitsu::amdgpu
