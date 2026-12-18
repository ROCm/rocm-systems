// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_types.h"

namespace rocjitsu::amdgpu {

// The KIQ broadcasts a PASID invalidation. GART uses the hub registers.
constexpr std::optional<uint16_t> invalidate_pasid(std::span<const uint32_t> words) {
  if (words.size() != 1 || (words[0] & 0x1fe0000fu) != 1u) {
    return std::nullopt;
  }
  return static_cast<uint16_t>(words[0] >> 5);
}

// Direct scheduling reserves no VMIDs, queues, OAC or GDS. The optional
// cleaner address uses 48 bits in units of 256 bytes.
constexpr bool accepts_resources(std::span<const uint32_t> words) {
  return words.size() == 7 && !words[0] && !words[1] && !words[2] && !(words[4] & ~0xffu) &&
         !words[5] && !words[6];
}
inline constexpr Pm4KernelPacketFormat kGfx9KiqPackets{invalidate_pasid, accepts_resources};

} // namespace rocjitsu::amdgpu
