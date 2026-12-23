// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"

#include <array>
#include <cstdint>

namespace rocjitsu::amdgpu {

/// @brief Physical-address width selected by a GPU product profile.
enum class GfxPhysicalAddressWidth : uint8_t {
  Bits48 = 48,
  Bits52 = 52,
};

/// @brief Virtual-address width selected by a GPU product profile.
enum class GfxVirtualAddressWidth : uint8_t {
  Bits48 = 48,
  Bits57 = 57,
};

/// @brief Product-selected fields consumed by the common page-table and GART walks.
class GfxVmConfig {
public:
  GfxVirtualAddressWidth virtual_address_width;
  GfxPhysicalAddressWidth physical_address_width;
  bool (*is_leaf)(uint32_t shift, uint64_t entry);
  uint8_t mtype_shift;
  std::array<GfxPteMtype, 4> mtypes;
  bool gart_requires_system;
  bool allows_snooped_peer;

  constexpr bool operator==(const GfxVmConfig &) const = default;

  [[nodiscard]] constexpr uint8_t page_table_levels() const {
    return virtual_address_width == GfxVirtualAddressWidth::Bits48 ? 4 : 5;
  }
  [[nodiscard]] constexpr GfxPteMtype memory_type(uint64_t entry) const {
    return mtypes[(entry >> mtype_shift) & 3];
  }
};

} // namespace rocjitsu::amdgpu
