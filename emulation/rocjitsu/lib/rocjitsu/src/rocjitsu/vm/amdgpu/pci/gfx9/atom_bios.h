// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/pci_boot_firmware.h"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace rocjitsu {

inline constexpr uint32_t kBiosScratchBase = 0x48;

constexpr PciBootFirmware boot_firmware(std::vector<std::byte> (*image)()) {
  // ATOM_S7_ASIC_INIT_COMPLETE in the scratch bank advertised by the BIOS shadow.
  return {.image = image, .ready_dword = kBiosScratchBase + 7, .ready_value = 0x200};
}

struct AtomBoardInfo {
  std::string_view name;
  uint32_t engine_clock;
  uint32_t memory_clock;
};

[[nodiscard]] std::vector<std::byte> atom_image(const AtomBoardInfo &board);

} // namespace rocjitsu
