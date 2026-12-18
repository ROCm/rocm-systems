// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx1250/smu.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/profile.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"

#include "rocjitsu/vm/amdgpu/hsa_clock.h"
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

// SMUIO 15.0.8 exposes the free-running GPU clock to the KFD clock query.
class SmuIoGoldenClock final : public IpBlockModel {
public:
  explicit SmuIoGoldenClock(IpRegisterWindow registers)
      : IpBlockModel("SMUIO golden clock", std::move(registers)) {}
  std::vector<RegisterClaim> claims() const override {
    return {{0, kMcmConfig, 1}, {1, kCounterUpper, 2}};
  }
  bool reset() override {
    return registers_.define_read_only(0, kMcmConfig, 0) &&
           registers_.define_counter(1, kCounterUpper,
                                     [] {
                                       return static_cast<uint32_t>(
                                           amdgpu::gpu_timestamp(IsaFamily::Cdna5) >> 32);
                                     }) &&
           registers_.define_counter(1, kCounterLower, [] {
             return static_cast<uint32_t>(amdgpu::gpu_timestamp(IsaFamily::Cdna5));
           });
  }

private:
  static constexpr uint32_t kMcmConfig = 0x23;
  static constexpr uint32_t kCounterUpper = 0x30;
  static constexpr uint32_t kCounterLower = 0x31;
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
  return kMp11508Ip.matches(block) && block.instance == 0 && block.register_bases.size() > kSegment;
}

uint32_t handle_message(IpRegisterWindow &registers, PciMemoryAccess &memory,
                        std::optional<uint64_t> &driver_table, uint32_t message) {
  uint32_t response = kOk;
  switch (message) {
  case 2: // GetSmuVersion: the model has no loaded power-management firmware.
    registers.write(kSegment, kArg0, 0);
    break;
  case kDriverReset: // The host's BAR command path owns the reset boundary.
    response = kRejected;
    break;
  case 4: // GetDriverIfVersion
    registers.write(kSegment, kArg0, kDriverIfVersion);
    break;
  case 5: // EnableAllSmuFeatures: the fixed-power model has no dynamic features.
    break;
  case 6: // GetMetricsVersion
    registers.write(kSegment, kArg0, kMetricsVersion);
    break;
  case 7:      // GetMetricsTable, sizeof(MetricsTable_t), version 0xf.
  case 0x29: { // GetStaticMetricsTable, sizeof(StaticMetricsTable_t), version 1.
    // The model has no firmware telemetry or dynamic power/clock features.
    constexpr std::array<std::byte, 1128> fixed_power_metrics{};
    const auto table = std::span(fixed_power_metrics).first(message == 7 ? 1128 : 388);
    if (!driver_table || !memory.write_vram(*driver_table, table)) {
      response = kFailed;
    }
    break;
  }
  case 8: // GetEnabledSmuFeatures returns a 128-bit mask.
    for (uint32_t arg = 0; arg < kArguments; ++arg) {
      registers.write(kSegment, kArg0 + arg, 0);
    }
    break;
  case 9: // SetDriverDramAddr
    driver_table =
        (uint64_t{registers.read(kSegment, kArg0 + 1)} << 32) | registers.read(kSegment, kArg0);
    break;
  case 0xa: // SetToolsDramAddr: firmware logging is disabled on the model.
    break;
  case 0xe: // GetPptLimit: no programmable power limit.
    registers.write(kSegment, kArg0, 0);
    break;
  case 0x16: // PrepareForDriverUnload
    driver_table.reset();
    break;
  default:
    response = kUnknown;
    break;
  }
  return response;
}

constexpr SmuMailboxLayout kMailbox = {
    .segment = kSegment,
    .message = kMessage,
    .response = kResponse,
    .arg0 = kArg0,
    .arguments = kArguments,
    .driver_reset = kDriverReset,
    .ok = kOk,
    .rejected = kRejected,
    .failed = kFailed,
    .handle_message = handle_message,
};

} // namespace

std::unique_ptr<IpBlockModel> make_gfx1250_smu(const IpBlock &block, IpRegisterWindow registers) {
  return supports_smu(block) ? std::make_unique<SmuBlockModel>(std::move(registers), kMailbox)
                             : nullptr;
}

std::unique_ptr<IpBlockModel> gfx1250_make_smuio(const IpBlock &, IpRegisterWindow registers) {
  return std::make_unique<SmuIoGoldenClock>(std::move(registers));
}

std::unique_ptr<IpBlockModel> make_gfx1250_smn_window(const GpuPciDeviceSpec &spec,
                                                      IpRegisterWindow registers) {
  if (!std::ranges::any_of(spec.discovery.blocks, supports_smu)) {
    return nullptr;
  }
  return std::make_unique<SmuSmnWindow>(std::move(registers));
}

} // namespace rocjitsu
