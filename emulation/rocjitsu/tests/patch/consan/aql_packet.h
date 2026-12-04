// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace rocjitsu::consan::test {

/// @brief Initialize a producer-owned AQL slot while its header remains INVALID.
/// @details The caller owns an unpublished, INVALID slot and publishes its final
/// header only after completing the body. Header zero is VENDOR_SPECIFIC.
template <typename Packet> void clear_packet_body(Packet &packet) {
  static_assert(std::is_standard_layout_v<Packet> && std::is_trivially_copyable_v<Packet>);
  static_assert(offsetof(Packet, header) == 0);
  static_assert(std::is_same_v<decltype(packet.header), uint16_t>);
  const size_t header_bytes = sizeof(packet.header);
  std::memset(reinterpret_cast<uint8_t *>(&packet) + header_bytes, 0,
              sizeof(packet) - header_bytes);
}

/// @brief Copy a prepared packet body without publishing its source header.
template <typename Destination, typename Source>
void copy_packet_body(Destination &destination, const Source &source) {
  static_assert(std::is_standard_layout_v<Destination> &&
                std::is_trivially_copyable_v<Destination>);
  static_assert(std::is_standard_layout_v<Source> && std::is_trivially_copyable_v<Source>);
  static_assert(offsetof(Destination, header) == 0 && offsetof(Source, header) == 0);
  static_assert(std::is_same_v<decltype(destination.header), uint16_t> &&
                std::is_same_v<decltype(source.header), uint16_t>);
  static_assert(sizeof(destination) == sizeof(source));
  const size_t header_bytes = sizeof(destination.header);
  std::memcpy(reinterpret_cast<uint8_t *>(&destination) + header_bytes,
              reinterpret_cast<const uint8_t *>(&source) + header_bytes,
              sizeof(destination) - header_bytes);
}

inline void publish_packet_header(uint16_t &header, uint16_t value) {
  std::atomic_ref<uint16_t>(header).store(value, std::memory_order_release);
}

} // namespace rocjitsu::consan::test
