// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/smu_block_model.h"

namespace rocjitsu {

std::vector<RegisterClaim> SmuBlockModel::claims() const {
  return {{layout_.segment, layout_.message, 1},
          {layout_.segment, layout_.response, 1},
          {layout_.segment, layout_.arg0, layout_.arguments}};
}

bool SmuBlockModel::reset() {
  mode2_pending_ = false;
  driver_table_.reset();
  bool valid = registers_.define(layout_.segment, layout_.message, 0);
  valid &= registers_.define(layout_.segment, layout_.response, layout_.ok);
  for (uint32_t arg = 0; arg < layout_.arguments; ++arg) {
    valid &= registers_.define(layout_.segment, layout_.arg0 + arg, 0);
  }
  return valid;
}

bool SmuBlockModel::is_reset_command(uint64_t offset, uint32_t value) const {
  return value == layout_.driver_reset &&
         registers_.resolve(layout_.segment, layout_.message) == offset;
}

bool SmuBlockModel::begin_mode2() {
  if (mode2_pending_) {
    return false;
  }
  registers_.write(layout_.segment, layout_.message, layout_.driver_reset);
  const bool supported = registers_.read(layout_.segment, layout_.arg0) == 2;
  registers_.write(layout_.segment, layout_.response, supported ? 0 : layout_.rejected);
  mode2_pending_ = supported;
  return supported;
}

void SmuBlockModel::finish_mode2(bool success) {
  mode2_pending_ = false;
  if (success) {
    driver_table_.reset();
  }
  registers_.write(layout_.segment, layout_.response, success ? layout_.ok : layout_.failed);
}

void SmuBlockModel::observe_register_write(uint64_t offset, PciMemoryAccess &memory) {
  if (mode2_pending_) {
    // Only completion may publish a response while the command drains.
    if (registers_.resolve(layout_.segment, layout_.response) == offset) {
      registers_.write(layout_.segment, layout_.response, 0);
    }
    return;
  }
  if (registers_.resolve(layout_.segment, layout_.message) != offset) {
    return;
  }
  const uint32_t message = registers_.read(layout_.segment, layout_.message);
  const uint32_t response = layout_.handle_message(registers_, memory, driver_table_, message);
  registers_.write(layout_.segment, layout_.response, response);
}

} // namespace rocjitsu
