// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"

namespace rocjitsu {

/// The SMU 15.0.8 host message port and its NBIF indirect readiness probe.
class SmuBlockModel final : public IpBlockModel {
public:
  static std::unique_ptr<IpBlockModel> create(const IpBlock &block, const IpDiscoverySpec &,
                                              IpRegisterWindow registers);
  static std::unique_ptr<IpBlockModel> create_smn_window(const IpBlock &nbif,
                                                         const IpDiscoverySpec &discovery,
                                                         IpRegisterWindow registers);
  std::vector<RegisterClaim> claims() const override;
  bool reset() override;
  void observe_register_write(uint64_t offset, PciMemoryAccess &memory) override;

  /// The PCI shell performs driver reset outside its register command lock.
  bool is_reset_command(uint64_t offset, uint32_t value) const;
  bool begin_mode2();
  bool mode2_pending() const { return mode2_pending_; }
  void finish_mode2(bool success);

private:
  explicit SmuBlockModel(IpRegisterWindow registers);
  std::optional<uint64_t> driver_table_;
  bool mode2_pending_ = false;
};

} // namespace rocjitsu
