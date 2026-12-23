// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

namespace rocjitsu {

inline void put_firmware_u16(std::span<std::byte> into, std::size_t at, uint16_t value) {
  into[at] = static_cast<std::byte>(value & 0xff);
  into[at + 1] = static_cast<std::byte>((value >> 8) & 0xff);
}

inline void put_firmware_u32(std::span<std::byte> into, std::size_t at, uint32_t value) {
  put_firmware_u16(into, at, static_cast<uint16_t>(value & 0xffff));
  put_firmware_u16(into, at + 2, static_cast<uint16_t>((value >> 16) & 0xffff));
}

/// @brief The driver's checksum: a plain sum of bytes, truncated to 16 bits.
inline uint16_t firmware_byte_sum(std::span<const std::byte> bytes) {
  return std::accumulate(bytes.begin(), bytes.end(), uint16_t{0},
                         [](uint16_t total, std::byte value) {
                           return static_cast<uint16_t>(total + std::to_integer<uint8_t>(value));
                         });
}

} // namespace rocjitsu
