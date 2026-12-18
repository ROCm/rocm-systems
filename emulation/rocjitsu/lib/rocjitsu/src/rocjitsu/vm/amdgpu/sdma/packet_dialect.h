// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace rocjitsu::amdgpu {

struct SdmaHdpRegisters {
  uint64_t done;
  uint64_t request;
};

/// @brief Selects the SDMA packet layout and ordinary linear-copy count width.
/// @details LegacyExtendedCount retains the legacy layout but extends ordinary
/// linear-copy counts from 22 to 30 bits.
enum class SdmaPacketDialect {
  Legacy,
  LegacyExtendedCount,
  Gfx11Plus,
  Gfx1250,
  /// RDNA4 keeps the gfx11 packet sizes. COPY_LINEAR_RECT uses the GFX12 placement.
  Rdna4,
};

} // namespace rocjitsu::amdgpu
