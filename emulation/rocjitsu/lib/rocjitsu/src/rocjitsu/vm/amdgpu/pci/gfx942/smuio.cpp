// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx942/smuio.h"

#include <utility>

namespace rocjitsu {
namespace {

// SMUIO 13.0.3 reports the MI300X OAM form factor through MCM_CONFIG.
class SmuIoPackageRegisters final : public IpBlockModel {
public:
  explicit SmuIoPackageRegisters(IpRegisterWindow registers)
      : IpBlockModel("SMUIO package configuration", std::move(registers)) {}
  std::vector<RegisterClaim> claims() const override { return {{1, kMcmConfig, 1}}; }
  bool reset() override { return registers_.define_read_only(1, kMcmConfig, 1u << 2); }

private:
  static constexpr uint32_t kMcmConfig = 0x23;
};

} // namespace

std::unique_ptr<IpBlockModel> gfx942_make_smuio(const IpBlock &, IpRegisterWindow registers) {
  return std::make_unique<SmuIoPackageRegisters>(std::move(registers));
}

} // namespace rocjitsu
