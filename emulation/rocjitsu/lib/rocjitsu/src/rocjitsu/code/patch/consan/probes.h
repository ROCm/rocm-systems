// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <span>

namespace rocjitsu::consan {

// The last common access argument carries a bank mask above the repeated-site bit.
// Supported quotas are powers of two, so the bank mask is quota minus one.
inline constexpr uint32_t kRepeatedSiteBit = 1u;
inline constexpr uint32_t kDirectToLdsBit = 1u << 31;
inline constexpr uint32_t kTensorStoreBit = 1u << 30;
inline constexpr uint32_t kTensorAliasBit = 1u << 29;
inline constexpr unsigned kBankMaskShift = 1;
[[nodiscard]] constexpr uint32_t access_probe_flags(uint32_t quota, bool repeated) {
  return ((quota - 1) << kBankMaskShift) | (repeated ? kRepeatedSiteBit : 0u);
}

/// @brief Build-owned standalone probe image for one concrete target/wave mode.
[[nodiscard]] std::span<const uint8_t> lds_probe_image(uint32_t target, uint32_t wave_size);

} // namespace rocjitsu::consan
