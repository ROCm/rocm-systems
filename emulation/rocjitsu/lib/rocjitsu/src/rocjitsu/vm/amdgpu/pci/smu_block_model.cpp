// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/smu_block_model.h"

#include <algorithm>
#include <array>

namespace rocjitsu {
namespace {

// nbio_7_11_0_offset.h and smu_v15_0_8_check_fw_status().
constexpr uint32_t kPcieIndex2 = 0xe;
constexpr uint32_t kPcieData2 = 0xf;
constexpr uint32_t kMp1FirmwareFlags = 0x03b10024;

class SmuSmnWindow final : public IpBlockModel {
public:
  explicit SmuSmnWindow(IpRegisterWindow registers)
      : IpBlockModel("the NBIF SMN window", std::move(registers)) {}
  std::vector<RegisterClaim> claims() const override { return {{0, kPcieIndex2, 2}}; }
  bool reset() override {
    return registers_.define(0, kPcieIndex2, 0) && registers_.define_read_only(0, kPcieData2, 0);
  }
  void observe_register_write(uint64_t offset, PciMemoryAccess &) override {
    if (registers_.resolve(0, kPcieIndex2) == offset) {
      const uint32_t selected = registers_.read(0, kPcieIndex2);
      registers_.write(0, kPcieData2, selected == kMp1FirmwareFlags ? 1 : 0);
    }
  }
};

// mp_15_0_8_offset.h, smu_v15_0_8_ppsmc.h and smu_v15_0_8_pmfw.h.
constexpr uint32_t kSegment = 2;
constexpr uint32_t kMessage = 0x68;
constexpr uint32_t kResponse = 0x69;
constexpr uint32_t kArg0 = 0x6a;
constexpr uint32_t kArguments = 4;
constexpr uint32_t kOk = 1;
constexpr uint32_t kFailed = 0xff;
constexpr uint32_t kUnknown = 0xfe;
constexpr uint32_t kRejected = 0xfd;
constexpr uint32_t kDriverReset = 3;
constexpr uint32_t kDriverIfVersion = 0x007d0000;
constexpr uint32_t kMetricsVersion = 0xf;

bool supports_smu(const IpBlock &block) {
  return block.hardware_id == IpHardwareId::Mp1 && block.instance == 0 && block.major == 15 &&
         block.minor == 0 && block.revision == 8 && block.register_bases.size() > kSegment;
}

} // namespace

SmuBlockModel::SmuBlockModel(IpRegisterWindow registers)
    : IpBlockModel("the SMU 15.0.8 message port", std::move(registers)) {}

std::unique_ptr<IpBlockModel> SmuBlockModel::create(const IpBlock &block, const IpDiscoverySpec &,
                                                    IpRegisterWindow registers) {
  return supports_smu(block)
             ? std::unique_ptr<SmuBlockModel>(new SmuBlockModel(std::move(registers)))
             : nullptr;
}

std::unique_ptr<IpBlockModel> SmuBlockModel::create_smn_window(const IpBlock &nbif,
                                                               const IpDiscoverySpec &discovery,
                                                               IpRegisterWindow registers) {
  if (nbif.major != 7 || nbif.minor != 11 || nbif.revision > 3 ||
      !std::ranges::any_of(discovery.blocks, supports_smu)) {
    return nullptr;
  }
  return std::make_unique<SmuSmnWindow>(std::move(registers));
}

std::vector<RegisterClaim> SmuBlockModel::claims() const {
  return {{kSegment, kMessage, 2 + kArguments}};
}

bool SmuBlockModel::reset() {
  mode2_pending_ = false;
  driver_table_.reset();
  bool valid = true;
  for (uint32_t reg = kMessage; reg < kArg0 + kArguments; ++reg) {
    valid &= registers_.define(kSegment, reg, reg == kResponse ? kOk : 0);
  }
  return valid;
}

bool SmuBlockModel::is_reset_command(uint64_t offset, uint32_t value) const {
  return value == kDriverReset && registers_.resolve(kSegment, kMessage) == offset;
}

bool SmuBlockModel::begin_mode2() {
  if (mode2_pending_) {
    return false;
  }
  registers_.write(kSegment, kMessage, kDriverReset);
  const bool supported = registers_.read(kSegment, kArg0) == 2;
  registers_.write(kSegment, kResponse, supported ? 0 : kRejected);
  mode2_pending_ = supported;
  return supported;
}

void SmuBlockModel::finish_mode2(bool success) {
  mode2_pending_ = false;
  if (success) {
    driver_table_.reset();
  }
  registers_.write(kSegment, kResponse, success ? kOk : kFailed);
}

void SmuBlockModel::observe_register_write(uint64_t offset, PciMemoryAccess &memory) {
  if (mode2_pending_) {
    // Only completion may publish a response while the command drains.
    if (registers_.resolve(kSegment, kResponse) == offset) {
      registers_.write(kSegment, kResponse, 0);
    }
    return;
  }
  if (registers_.resolve(kSegment, kMessage) != offset) {
    return;
  }
  uint32_t response = kOk;
  const uint32_t message = registers_.read(kSegment, kMessage);
  switch (message) {
  case 2: // GetSmuVersion: the model has no loaded power-management firmware.
    registers_.write(kSegment, kArg0, 0);
    break;
  case kDriverReset: // The host's BAR command path owns the reset boundary.
    response = kRejected;
    break;
  case 4: // GetDriverIfVersion
    registers_.write(kSegment, kArg0, kDriverIfVersion);
    break;
  case 5: // EnableAllSmuFeatures: the fixed-power model has no dynamic features.
    break;
  case 6: // GetMetricsVersion
    registers_.write(kSegment, kArg0, kMetricsVersion);
    break;
  case 7:      // GetMetricsTable, sizeof(MetricsTable_t), version 0xf.
  case 0x29: { // GetStaticMetricsTable, sizeof(StaticMetricsTable_t), version 1.
    // The model has no firmware telemetry or dynamic power/clock features.
    constexpr std::array<std::byte, 1128> fixed_power_metrics{};
    const auto table = std::span(fixed_power_metrics).first(message == 7 ? 1128 : 388);
    if (!driver_table_ || !memory.write_vram(*driver_table_, table)) {
      response = kFailed;
    }
    break;
  }
  case 8: // GetEnabledSmuFeatures returns a 128-bit mask.
    for (uint32_t arg = 0; arg < kArguments; ++arg) {
      registers_.write(kSegment, kArg0 + arg, 0);
    }
    break;
  case 9: // SetDriverDramAddr
    driver_table_ =
        (uint64_t{registers_.read(kSegment, kArg0 + 1)} << 32) | registers_.read(kSegment, kArg0);
    break;
  case 0xa: // SetToolsDramAddr: firmware logging is disabled on the model.
    break;
  case 0xe: // GetPptLimit: no programmable power limit.
    registers_.write(kSegment, kArg0, 0);
    break;
  case 0x16: // PrepareForDriverUnload
    driver_table_.reset();
    break;
  default:
    response = kUnknown;
    break;
  }
  registers_.write(kSegment, kResponse, response);
}

} // namespace rocjitsu
