// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"

#include <optional>
#include <utility>

namespace rocjitsu {

struct SmuMailboxLayout {
  uint32_t segment;
  uint32_t message;
  uint32_t response;
  uint32_t arg0;
  uint32_t arguments;
  uint32_t driver_reset;
  uint32_t ok;
  uint32_t rejected;
  uint32_t failed;
  uint32_t (*handle_message)(IpRegisterWindow &, PciMemoryAccess &,
                             std::optional<uint64_t> &driver_table, uint32_t message);
};

/// Shared SMU mailbox registers and the driver-owned mode-2 reset handshake.
class SmuBlockModel final : public IpBlockModel {
public:
  SmuBlockModel(IpRegisterWindow registers, const SmuMailboxLayout &layout)
      : IpBlockModel("the SMU message port", std::move(registers)), layout_(layout) {}
  std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  void observe_register_write(uint64_t offset, PciMemoryAccess &memory) override;
  bool is_reset_command(uint64_t offset, uint32_t value) const;
  bool begin_mode2();
  bool mode2_pending() const { return mode2_pending_; }
  void finish_mode2(bool success);

private:
  const SmuMailboxLayout &layout_;
  std::optional<uint64_t> driver_table_;
  bool mode2_pending_ = false;
};

} // namespace rocjitsu
