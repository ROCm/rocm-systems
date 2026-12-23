// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/register_set.h"

#include <format>
#include <string>
#include <string_view>

namespace rocjitsu {

/// Format a register or indexed register range for diagnostics.
[[nodiscard]] inline std::string format_register_name(RegisterRef reg) {
  const auto indexed = [&](std::string_view prefix) {
    if (reg.width <= 1) {
      return std::format("{}{}", prefix, reg.index);
    }
    return std::format("{}[{}:{}]", prefix, reg.index, reg.index + reg.width - 1);
  };
  switch (reg.cls) {
  case RegClass::VGPR:
    return indexed("v");
  case RegClass::SGPR:
    return indexed("s");
  case RegClass::TTMP:
    return indexed("ttmp");
  case RegClass::ACC_VGPR:
    return indexed("acc");
  case RegClass::EXEC:
    return "exec";
  case RegClass::VCC:
    return "vcc";
  case RegClass::SCC:
    return "scc";
  case RegClass::M0:
    return "m0";
  case RegClass::FLAT_SCRATCH:
    return "flat_scratch";
  case RegClass::PC:
    return "pc";
  }
  return "unknown register";
}

} // namespace rocjitsu
