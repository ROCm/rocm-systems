// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/sdma/packet_dialect.h"

#include <cstdint>
#include <optional>
#include <span>

namespace rocjitsu::amdgpu {

struct SdmaGcrLayout {
  uint8_t dwords;
  uint8_t control;
  uint32_t writeback;
  uint32_t invalidate;
};

struct SdmaRectLayout {
  uint8_t xy_last;
  uint8_t z_last;
  uint8_t pitch_first;
  uint32_t slice_mask;
  uint32_t endian_mask;
};

struct SdmaSwapLayout {
  uint32_t header_mask;
  uint32_t parameter_mask;
  uint32_t alignment;
};

enum class SdmaHdpPoll { Other, Flush, Malformed };

struct SdmaPacketFormat {
  SdmaGcrLayout gcr;
  SdmaRectLayout rect;
  uint32_t linear_count_mask;
  uint32_t broadcast_mask;
  std::optional<SdmaSwapLayout> swap;
  SdmaHdpPoll (*hdp_poll)(std::span<const uint32_t>, std::optional<SdmaHdpRegisters>) = nullptr;
  std::optional<uint32_t> (*register_byte_offset)(uint32_t header, uint32_t address) = nullptr;
  bool large_sub_window = false;
  bool copy_wait_signal = false;
  bool fence_poll64 = false;
  bool generate_ptes = false;
  bool linear_signal_add = false;
  bool fill_repeats_dword = false;
};

[[nodiscard]] const SdmaPacketFormat &sdma_packet_format(SdmaPacketDialect dialect);

} // namespace rocjitsu::amdgpu
