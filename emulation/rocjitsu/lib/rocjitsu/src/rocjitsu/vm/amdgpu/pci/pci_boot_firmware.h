// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rocjitsu {

struct PciBootFirmware {
  std::vector<std::byte> (*image)();
  uint32_t ready_dword;
  uint32_t ready_value;
};

} // namespace rocjitsu
