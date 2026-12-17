// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file queue_registers.h
/// @brief Ring fields common to hardware queue registers and their MQD images.

#pragma once

#include <array>
#include <concepts>
#include <cstdint>

namespace rocjitsu::amdgpu {

inline constexpr uint32_t kQueueDoorbellOffsetMask = 0x0ffffffc;

/// @brief Dword access shared by MMIO registers, captured HQDs and firmware MQDs.
template <typename Read>
concept QueueRegisterReader = requires(const Read &read, uint32_t offset) {
  { read(offset) } -> std::same_as<uint32_t>;
};

/// @brief Read consecutive low and high dwords of a queue register or MQD.
template <QueueRegisterReader Read>
[[nodiscard]] constexpr uint64_t read_queue_pair(const Read &read, uint32_t low) {
  return uint64_t{read(low)} | (uint64_t{read(low + 1)} << 32);
}

/// @brief Dword offsets relative to RB_CNTL, shared by driver rings,
/// user rings and the SDMA MQD for the corresponding IP version.
class SdmaRingLayout {
public:
  static constexpr uint32_t kControl = 0;
  static constexpr uint32_t kBase = 1;
  static constexpr uint32_t kRead = 3;
  static constexpr uint32_t kWrite = 5;
  static constexpr uint32_t kEnable = 1;

  uint32_t read_address_low;
  uint32_t read_address_high;
  uint32_t doorbell;
  uint32_t doorbell_offset;

  /// @brief Registers required for a doorbell-driven ring.
  [[nodiscard]] constexpr std::array<uint32_t, 9> registers() const {
    return {kControl,          kBase,    kBase + 1,      kRead, kRead + 1, read_address_low,
            read_address_high, doorbell, doorbell_offset};
  }
};

/// @brief Ring state at admission. The SDMA consumer cursor is in bytes.
struct SdmaRing {
  uint64_t base_address = 0;
  uint64_t read_pointer_address = 0;
  uint64_t read_pointer = 0;
  uint32_t size_bytes = 0;
  uint32_t doorbell_offset = 0;
  bool active = false;
};

/// @brief Decode the common SDMA registers. Zero capacity rejects a size
/// or a base that cannot be represented in the queue registry.
template <QueueRegisterReader Read>
[[nodiscard]] constexpr SdmaRing decode_sdma_ring(const SdmaRingLayout &layout, const Read &read) {
  const uint32_t control = read(SdmaRingLayout::kControl);
  const uint32_t size = (control >> 1) & 31u;
  const uint64_t base = read_queue_pair(read, SdmaRingLayout::kBase);
  return {.base_address = base << 8,
          .read_pointer_address = uint64_t{read(layout.read_address_low)} |
                                  (uint64_t{read(layout.read_address_high)} << 32),
          .read_pointer = read_queue_pair(read, SdmaRingLayout::kRead),
          .size_bytes = size < 30 && (base >> 56) == 0 ? 4u << size : 0u,
          .doorbell_offset = read(layout.doorbell_offset) & kQueueDoorbellOffsetMask,
          .active = (control & SdmaRingLayout::kEnable) != 0 &&
                    (read(layout.doorbell) & (1u << 28)) != 0};
}

} // namespace rocjitsu::amdgpu
