// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/sdma/packet_format.h"

#include <algorithm>
#include <array>

namespace rocjitsu::amdgpu {

// ROCr's parameterless HDP flush is a POLL_REGMEM. Kernel rings may also
// issue NBIO 7.9's request/done handshake for either SDMA engine.
inline SdmaHdpPoll sdma44_hdp_poll(std::span<const uint32_t> words,
                                   std::optional<SdmaHdpRegisters> registers) {
  constexpr std::array<uint32_t, 6> rocr_flush = {8, 0, 0x80000000, 0, 0, 0};
  if (words.size() != rocr_flush.size()) {
    return SdmaHdpPoll::Malformed;
  }
  if (std::ranges::equal(words, rocr_flush)) {
    return SdmaHdpPoll::Flush;
  }
  const uint32_t header = words[0];
  if (!(header & (1u << 26)) || (header & (1u << 31))) {
    return SdmaHdpPoll::Other;
  }
  const auto mask = words[4];
  if (!registers || header != 0x34000008 || words[1] != registers->done ||
      words[2] != registers->request || (mask != 0x400 && mask != 0x800) || words[3] != mask) {
    return SdmaHdpPoll::Malformed;
  }
  return SdmaHdpPoll::Flush;
}

constexpr std::optional<uint32_t> sdma44_register_byte_offset(uint32_t header, uint32_t dword) {
  if ((header >> 28) != 0xf || dword > 0x3ffff) {
    return std::nullopt;
  }
  return dword * sizeof(uint32_t);
}

inline constexpr SdmaPacketFormat kLegacyPackets{
    .gcr = {.dwords = 5, .control = 2, .writeback = 1u << 31, .invalidate = 3u << 29},
    .rect = {.xy_last = 13,
             .z_last = 10,
             .pitch_first = 13,
             .slice_mask = 0x0fffffff,
             .endian_mask = (3u << 16) | (3u << 24)},
    .linear_count_mask = 0x003fffff,
    .broadcast_mask = 1u << 28,
    .swap = std::nullopt};

// Also selected for targets that use the same extended-count packet dialect.
inline constexpr auto kExtendedCountPackets = [] {
  auto format = kLegacyPackets;
  format.linear_count_mask = 0x3fffffff;
  format.swap =
      SdmaSwapLayout{.header_mask = 0xffff, .parameter_mask = 0x1c1c0000, .alignment = 64};
  format.hdp_poll = sdma44_hdp_poll;
  format.register_byte_offset = sdma44_register_byte_offset;
  format.large_sub_window = true;
  return format;
}();

} // namespace rocjitsu::amdgpu
